#!/usr/bin/env python3

import math

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

from .bev_common import LatestMapSaver, numpy_to_image


class BEVHeightNode(Node):
    """
    Persistent point-cloud-to-BEV accumulator.

    Incoming clouds are accumulated at full sensor rate. Full float maps are
    regenerated/published only at map_publish_rate_hz, which avoids recalculating
    a complete grid for every PointCloud2 callback.
    """

    def __init__(self):
        super().__init__('bev_height_node')

        self.declare_parameter('pointcloud_topic', '/zed/zed_node/points')
        self.declare_parameter('target_frame', 'odom')
        self.declare_parameter('use_latest_tf', True)
        self.declare_parameter('tf_timeout_sec', 0.20)

        self.declare_parameter('resolution', 0.10)
        self.declare_parameter('x_min', -20.0)
        self.declare_parameter('x_max', 20.0)
        self.declare_parameter('y_min', -20.0)
        self.declare_parameter('y_max', 20.0)

        self.declare_parameter('map_publish_rate_hz', 10.0)
        self.declare_parameter('confidence_count_scale', 20.0)
        self.declare_parameter('confidence_std_scale', 0.05)

        self.declare_parameter('save_dir', '~/bev_maps')
        self.declare_parameter('save_latest', True)
        self.declare_parameter('save_final', True)
        self.declare_parameter('save_preview', False)
        self.declare_parameter('save_every_n_updates', 50)

        self.pointcloud_topic = str(self.get_parameter('pointcloud_topic').value)
        self.target_frame = str(self.get_parameter('target_frame').value)
        self.use_latest_tf = bool(self.get_parameter('use_latest_tf').value)
        self.tf_timeout_sec = float(self.get_parameter('tf_timeout_sec').value)

        self.resolution = float(self.get_parameter('resolution').value)
        self.x_min = float(self.get_parameter('x_min').value)
        self.x_max = float(self.get_parameter('x_max').value)
        self.y_min = float(self.get_parameter('y_min').value)
        self.y_max = float(self.get_parameter('y_max').value)

        self.map_publish_rate_hz = float(self.get_parameter('map_publish_rate_hz').value)
        self.confidence_count_scale = float(self.get_parameter('confidence_count_scale').value)
        self.confidence_std_scale = float(self.get_parameter('confidence_std_scale').value)

        self.save_dir = str(self.get_parameter('save_dir').value)
        self.save_latest = bool(self.get_parameter('save_latest').value)
        self.save_final_enabled = bool(self.get_parameter('save_final').value)
        self.save_preview = bool(self.get_parameter('save_preview').value)
        self.save_every_n = max(1, int(self.get_parameter('save_every_n_updates').value))

        if self.resolution <= 0.0:
            raise ValueError('resolution must be > 0')
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError('invalid BEV bounds')
        if self.map_publish_rate_hz <= 0.0:
            raise ValueError('map_publish_rate_hz must be > 0')

        self.nx = int(math.ceil((self.x_max - self.x_min) / self.resolution))
        self.ny = int(math.ceil((self.y_max - self.y_min) / self.resolution))
        self.n_cells = self.nx * self.ny

        # Persistent sufficient statistics: never reset per PointCloud2 callback.
        self.count = np.zeros((self.ny, self.nx), dtype=np.uint64)
        self.sum_z = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.sum_z2 = np.zeros((self.ny, self.nx), dtype=np.float64)

        self.height_pub = self.create_publisher(Image, '/bev_height', qos_profile_sensor_data)
        self.density_pub = self.create_publisher(Image, '/bev_density', qos_profile_sensor_data)
        self.std_pub = self.create_publisher(Image, '/bev_height_std', qos_profile_sensor_data)
        self.conf_pub = self.create_publisher(Image, '/bev_confidence', qos_profile_sensor_data)

        self.subscription = self.create_subscription(
            PointCloud2,
            self.pointcloud_topic,
            self.pointcloud_callback,
            qos_profile_sensor_data,
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        common_meta = {
            'resolution_m_per_cell': self.resolution,
            'x_min_m': self.x_min,
            'x_max_m': self.x_max,
            'y_min_m': self.y_min,
            'y_max_m': self.y_max,
            'target_frame': self.target_frame,
            'grid_indexing': 'row j -> y_min+(j+0.5)*res; col i -> x_min+(i+0.5)*res',
        }

        saver_kwargs = dict(
            save_latest=self.save_latest,
            save_final=self.save_final_enabled,
            save_preview=self.save_preview,
        )
        self.savers = {
            'height': LatestMapSaver(
                self.save_dir, 'bev_height',
                {**common_meta, 'units': 'm', 'definition': 'persistent mean height'},
                **saver_kwargs,
            ),
            'density': LatestMapSaver(
                self.save_dir, 'bev_density',
                {**common_meta, 'units': 'points/m^2', 'definition': 'cumulative point density'},
                **saver_kwargs,
            ),
            'std': LatestMapSaver(
                self.save_dir, 'bev_height_std',
                {**common_meta, 'units': 'm', 'definition': 'within-cell cumulative height standard deviation'},
                **saver_kwargs,
            ),
            'confidence': LatestMapSaver(
                self.save_dir, 'bev_confidence',
                {**common_meta, 'units': '0..1', 'definition': 'heuristic support x consistency'},
                **saver_kwargs,
            ),
        }

        self.last_cloud_stamp = None
        self.map_dirty = False
        self.map_update_counter = 0
        self.last_tf_warning_ns = 0

        self.publish_timer = self.create_timer(
            1.0 / self.map_publish_rate_hz,
            self.publish_maps_timer,
        )

        self.get_logger().info(
            f'Persistent BEV grid {self.nx}x{self.ny}, '
            f'{self.resolution:.3f} m/cell, frame={self.target_frame}, '
            f'publish={self.map_publish_rate_hz:.1f} Hz'
        )

    @staticmethod
    def quaternion_to_rotation(qx, qy, qz, qw):
        norm = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
        if norm < 1e-12:
            return np.eye(3, dtype=np.float64)

        qx, qy, qz, qw = qx/norm, qy/norm, qz/norm, qw/norm
        return np.array([
            [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
            [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
            [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy)],
        ], dtype=np.float64)

    def read_xyz(self, msg):
        try:
            xyz = point_cloud2.read_points_numpy(
                msg,
                field_names=('x', 'y', 'z'),
                skip_nans=True,
            )
            xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        except (AttributeError, TypeError, ValueError):
            pts = point_cloud2.read_points(
                msg,
                field_names=('x', 'y', 'z'),
                skip_nans=True,
            )
            xyz = np.asarray(
                [(float(p[0]), float(p[1]), float(p[2])) for p in pts],
                dtype=np.float64,
            )
            if xyz.size == 0:
                return np.empty((0, 3), dtype=np.float64)
            xyz = xyz.reshape(-1, 3)
        return xyz

    def _warn_tf(self, text):
        now_ns = self.get_clock().now().nanoseconds
        if now_ns - self.last_tf_warning_ns >= 2_000_000_000:
            self.get_logger().warning(text)
            self.last_tf_warning_ns = now_ns

    def transform_xyz(self, xyz, msg):
        """Apply exactly one transform from cloud frame into the persistent map frame."""
        if msg.header.frame_id == self.target_frame:
            return xyz

        lookup_time = Time() if self.use_latest_tf else Time.from_msg(msg.header.stamp)

        try:
            tf = self.tf_buffer.lookup_transform(
                self.target_frame,
                msg.header.frame_id,
                lookup_time,
                timeout=Duration(seconds=self.tf_timeout_sec),
            )
        except TransformException as exc:
            self._warn_tf(
                f'TF unavailable {msg.header.frame_id} -> {self.target_frame}: {exc}'
            )
            return None

        t = tf.transform.translation
        q = tf.transform.rotation
        rotation = self.quaternion_to_rotation(q.x, q.y, q.z, q.w)
        translation = np.array([t.x, t.y, t.z], dtype=np.float64)

        return xyz @ rotation.T + translation

    def pointcloud_callback(self, msg):
        xyz = self.read_xyz(msg)
        if xyz.size == 0:
            return

        finite = np.isfinite(xyz).all(axis=1)
        xyz = xyz[finite]
        if xyz.size == 0:
            return

        # One and only one TF transform.
        xyz = self.transform_xyz(xyz, msg)
        if xyz is None or xyz.size == 0:
            return

        in_bounds = (
            (xyz[:, 0] >= self.x_min) & (xyz[:, 0] < self.x_max)
            & (xyz[:, 1] >= self.y_min) & (xyz[:, 1] < self.y_max)
        )
        xyz = xyz[in_bounds]
        if xyz.size == 0:
            return

        i = ((xyz[:, 0] - self.x_min) / self.resolution).astype(np.int64)
        j = ((xyz[:, 1] - self.y_min) / self.resolution).astype(np.int64)
        z = xyz[:, 2].astype(np.float64, copy=False)

        # Fast C-level binning replaces repeated np.add.at indexed updates.
        cell = j * self.nx + i
        frame_count = np.bincount(cell, minlength=self.n_cells).reshape(self.ny, self.nx)
        frame_sum_z = np.bincount(
            cell,
            weights=z,
            minlength=self.n_cells,
        ).reshape(self.ny, self.nx)
        frame_sum_z2 = np.bincount(
            cell,
            weights=z * z,
            minlength=self.n_cells,
        ).reshape(self.ny, self.nx)

        self.count += frame_count.astype(np.uint64, copy=False)
        self.sum_z += frame_sum_z
        self.sum_z2 += frame_sum_z2

        self.last_cloud_stamp = msg.header.stamp
        self.map_dirty = True

    def build_maps(self):
        valid = self.count > 0
        if not np.any(valid):
            return None

        count_f = self.count.astype(np.float64)

        height = np.full((self.ny, self.nx), np.nan, dtype=np.float32)
        mean_z = np.zeros((self.ny, self.nx), dtype=np.float64)
        mean_z[valid] = self.sum_z[valid] / count_f[valid]
        height[valid] = mean_z[valid].astype(np.float32)

        variance = np.zeros((self.ny, self.nx), dtype=np.float64)
        variance[valid] = self.sum_z2[valid] / count_f[valid] - mean_z[valid] ** 2
        np.maximum(variance, 0.0, out=variance)

        height_std = np.full((self.ny, self.nx), np.nan, dtype=np.float32)
        height_std[valid] = np.sqrt(variance[valid]).astype(np.float32)

        density = (count_f / (self.resolution * self.resolution)).astype(np.float32)

        support = 1.0 - np.exp(
            -count_f / max(self.confidence_count_scale, 1e-6)
        )
        consistency = np.ones_like(support)
        consistency[valid] = np.exp(
            -(height_std[valid].astype(np.float64)
              / max(self.confidence_std_scale, 1e-6)) ** 2
        )
        confidence = (support * consistency).astype(np.float32)
        confidence[~valid] = 0.0

        return height, density, height_std, confidence

    def make_header(self):
        header = Header()
        header.frame_id = self.target_frame
        if self.last_cloud_stamp is not None:
            header.stamp = self.last_cloud_stamp
        else:
            header.stamp = self.get_clock().now().to_msg()
        return header

    def publish_maps_timer(self):
        if not self.map_dirty:
            return

        maps = self.build_maps()
        if maps is None:
            return

        height, density, height_std, confidence = maps
        header = self.make_header()

        self.height_pub.publish(numpy_to_image(height, header, '32FC1'))
        self.density_pub.publish(numpy_to_image(density, header, '32FC1'))
        self.std_pub.publish(numpy_to_image(height_std, header, '32FC1'))
        self.conf_pub.publish(numpy_to_image(confidence, header, '32FC1'))

        self.map_update_counter += 1
        write_latest = (self.map_update_counter % self.save_every_n == 0)

        self.savers['height'].update(height, header, write_latest=write_latest)
        self.savers['density'].update(density, header, write_latest=write_latest)
        self.savers['std'].update(height_std, header, write_latest=write_latest)
        self.savers['confidence'].update(confidence, header, write_latest=write_latest)

        self.map_dirty = False

    def destroy_node(self):
        # Rebuild once from the complete accumulator so *_final.npy includes the
        # newest points even if shutdown occurs between timer publications.
        maps = self.build_maps()
        if maps is not None:
            header = self.make_header()
            for key, array in zip(
                ('height', 'density', 'std', 'confidence'),
                maps,
            ):
                self.savers[key].update(array, header, write_latest=False)
                self.savers[key].save_final()

        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = BEVHeightNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
