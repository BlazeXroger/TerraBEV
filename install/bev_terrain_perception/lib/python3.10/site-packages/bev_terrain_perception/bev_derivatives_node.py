#!/usr/bin/env python3

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .bev_common import (
    LatestMapSaver,
    finite_difference_derivatives,
    image_to_numpy,
    numpy_to_image,
)


class BEVDerivativesNode(Node):
    """
    Compute first/second height derivatives once and reuse them for:
      /bev_slope
      /bev_normals
      /bev_curvature
    """

    def __init__(self):
        super().__init__('bev_derivatives_node')

        self.declare_parameter('height_topic', '/bev_height')
        self.declare_parameter('resolution', 0.10)
        self.declare_parameter('update_rate_hz', 5.0)

        self.declare_parameter('save_dir', '~/bev_maps')
        self.declare_parameter('save_latest', True)
        self.declare_parameter('save_final', True)
        self.declare_parameter('save_preview', False)
        self.declare_parameter('save_every_n_updates', 25)

        self.height_topic = str(self.get_parameter('height_topic').value)
        self.resolution = float(self.get_parameter('resolution').value)
        self.update_rate_hz = float(self.get_parameter('update_rate_hz').value)
        self.save_dir = str(self.get_parameter('save_dir').value)
        self.save_every_n = max(1, int(self.get_parameter('save_every_n_updates').value))

        if self.resolution <= 0.0 or self.update_rate_hz <= 0.0:
            raise ValueError('resolution and update_rate_hz must be > 0')

        saver_kwargs = dict(
            save_latest=bool(self.get_parameter('save_latest').value),
            save_final=bool(self.get_parameter('save_final').value),
            save_preview=bool(self.get_parameter('save_preview').value),
        )

        self.subscription = self.create_subscription(
            Image,
            self.height_topic,
            self.height_callback,
            qos_profile_sensor_data,
        )

        self.slope_pub = self.create_publisher(Image, '/bev_slope', qos_profile_sensor_data)
        self.normals_pub = self.create_publisher(Image, '/bev_normals', qos_profile_sensor_data)
        self.curvature_pub = self.create_publisher(Image, '/bev_curvature', qos_profile_sensor_data)

        common_meta = {'resolution_m_per_cell': self.resolution}
        self.savers = {
            'slope': LatestMapSaver(
                self.save_dir, 'bev_slope',
                {**common_meta, 'units': 'degrees'},
                **saver_kwargs,
            ),
            'normals': LatestMapSaver(
                self.save_dir, 'bev_normals',
                {**common_meta, 'units': 'unit_vector[nx,ny,nz]'},
                **saver_kwargs,
            ),
            'curvature': LatestMapSaver(
                self.save_dir, 'bev_curvature',
                {**common_meta, 'units': '1/m', 'definition': 'signed mean curvature'},
                **saver_kwargs,
            ),
        }

        self.latest_height = None
        self.latest_header = None
        self.data_dirty = False
        self.update_counter = 0

        self.timer = self.create_timer(1.0 / self.update_rate_hz, self.timer_callback)

    def height_callback(self, msg):
        try:
            self.latest_height = image_to_numpy(msg)
        except ValueError as exc:
            self.get_logger().error(str(exc))
            return
        self.latest_header = msg.header
        self.data_dirty = True

    def compute_outputs(self):
        h = self.latest_height
        zx, zy, zxx, zyy, zxy = finite_difference_derivatives(h, self.resolution)

        first_valid = np.isfinite(zx) & np.isfinite(zy)

        slope = np.full_like(h, np.nan, dtype=np.float32)
        slope[first_valid] = np.degrees(
            np.arctan(np.sqrt(zx[first_valid] ** 2 + zy[first_valid] ** 2))
        ).astype(np.float32)

        normals = np.full((h.shape[0], h.shape[1], 3), np.nan, dtype=np.float32)
        nx = -zx[first_valid]
        ny = -zy[first_valid]
        nz = np.ones_like(nx)
        norm = np.sqrt(nx * nx + ny * ny + nz * nz)
        normals[..., 0][first_valid] = nx / norm
        normals[..., 1][first_valid] = ny / norm
        normals[..., 2][first_valid] = nz / norm

        second_valid = (
            first_valid
            & np.isfinite(zxx)
            & np.isfinite(zyy)
            & np.isfinite(zxy)
        )
        curvature = np.full_like(h, np.nan, dtype=np.float32)

        numerator = (
            (1.0 + zy[second_valid] ** 2) * zxx[second_valid]
            - 2.0 * zx[second_valid] * zy[second_valid] * zxy[second_valid]
            + (1.0 + zx[second_valid] ** 2) * zyy[second_valid]
        )
        denominator = 2.0 * (
            1.0 + zx[second_valid] ** 2 + zy[second_valid] ** 2
        ) ** 1.5
        curvature[second_valid] = (numerator / denominator).astype(np.float32)

        return slope, normals, curvature

    def process_latest(self, publish=True, write_latest=False):
        if self.latest_height is None or self.latest_header is None:
            return

        slope, normals, curvature = self.compute_outputs()

        if publish:
            self.slope_pub.publish(numpy_to_image(slope, self.latest_header, '32FC1'))
            self.normals_pub.publish(numpy_to_image(normals, self.latest_header, '32FC3'))
            self.curvature_pub.publish(numpy_to_image(curvature, self.latest_header, '32FC1'))

        self.savers['slope'].update(slope, self.latest_header, write_latest=write_latest)
        self.savers['normals'].update(normals, self.latest_header, write_latest=write_latest)
        self.savers['curvature'].update(curvature, self.latest_header, write_latest=write_latest)

    def timer_callback(self):
        if not self.data_dirty:
            return

        self.update_counter += 1
        write_latest = (self.update_counter % self.save_every_n == 0)
        self.process_latest(publish=True, write_latest=write_latest)
        self.data_dirty = False

    def destroy_node(self):
        if self.latest_height is not None:
            self.process_latest(publish=False, write_latest=False)
            for saver in self.savers.values():
                saver.save_final()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = BEVDerivativesNode()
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
