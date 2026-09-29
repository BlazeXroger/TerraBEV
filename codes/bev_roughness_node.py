#!/usr/bin/env python3

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .bev_common import LatestMapSaver, image_to_numpy, numpy_to_image

try:
    import cv2
except ImportError as exc:
    raise ImportError('bev_roughness_node requires python3-opencv / cv2') from exc


class BEVRoughnessNode(Node):
    """
    Local RMS deviation from a best-fit plane over a square neighborhood.

    For a full symmetric window, the plane basis is orthogonal, allowing the
    local fit to be expressed with fast filter2D operations rather than one
    least-squares solve per cell.
    """

    def __init__(self):
        super().__init__('bev_roughness_node')

        self.declare_parameter('height_topic', '/bev_height')
        self.declare_parameter('resolution', 0.10)
        self.declare_parameter('window_size', 5)
        self.declare_parameter('update_rate_hz', 3.0)

        self.declare_parameter('save_dir', '~/bev_maps')
        self.declare_parameter('save_latest', True)
        self.declare_parameter('save_final', True)
        self.declare_parameter('save_preview', False)
        self.declare_parameter('save_every_n_updates', 15)

        self.height_topic = str(self.get_parameter('height_topic').value)
        self.resolution = float(self.get_parameter('resolution').value)
        self.window_size = int(self.get_parameter('window_size').value)
        self.update_rate_hz = float(self.get_parameter('update_rate_hz').value)
        self.save_dir = str(self.get_parameter('save_dir').value)
        self.save_every_n = max(1, int(self.get_parameter('save_every_n_updates').value))

        if self.window_size < 3:
            self.window_size = 3
        if self.window_size % 2 == 0:
            self.window_size += 1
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
        self.publisher = self.create_publisher(Image, '/bev_roughness', qos_profile_sensor_data)

        self.saver = LatestMapSaver(
            self.save_dir,
            'bev_roughness',
            {
                'resolution_m_per_cell': self.resolution,
                'window_size_cells': self.window_size,
                'units': 'm',
                'definition': 'local RMS residual from best-fit plane',
            },
            **saver_kwargs,
        )

        radius = self.window_size // 2
        coords = np.arange(-radius, radius + 1, dtype=np.float32) * self.resolution
        xx, yy = np.meshgrid(coords, coords)

        self.kx = xx.astype(np.float32)
        self.ky = yy.astype(np.float32)
        self.ones = np.ones((self.window_size, self.window_size), dtype=np.float32)
        self.n = float(self.window_size * self.window_size)
        self.sxx = float(np.sum(self.kx * self.kx))
        self.syy = float(np.sum(self.ky * self.ky))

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

    def compute_roughness(self):
        h = self.latest_height.astype(np.float32, copy=False)
        valid = np.isfinite(h)
        z = np.where(valid, h, 0.0).astype(np.float32)

        count = cv2.filter2D(
            valid.astype(np.float32), -1, self.ones,
            borderType=cv2.BORDER_CONSTANT,
        )
        sum_z = cv2.filter2D(z, -1, self.ones, borderType=cv2.BORDER_CONSTANT)
        sum_z2 = cv2.filter2D(z * z, -1, self.ones, borderType=cv2.BORDER_CONSTANT)
        sum_xz = cv2.filter2D(z, -1, self.kx, borderType=cv2.BORDER_CONSTANT)
        sum_yz = cv2.filter2D(z, -1, self.ky, borderType=cv2.BORDER_CONSTANT)

        # Closed-form plane fit is valid where the whole symmetric window exists.
        full = count >= (self.n - 0.5)

        c = sum_z / self.n
        a = sum_xz / max(self.sxx, 1e-12)
        b = sum_yz / max(self.syy, 1e-12)

        mse = (
            sum_z2 / self.n
            - (a * a) * (self.sxx / self.n)
            - (b * b) * (self.syy / self.n)
            - c * c
        )
        mse = np.maximum(mse, 0.0)

        roughness = np.full_like(h, np.nan, dtype=np.float32)
        roughness[full] = np.sqrt(mse[full]).astype(np.float32)
        return roughness

    def process_latest(self, publish=True, write_latest=False):
        if self.latest_height is None or self.latest_header is None:
            return

        roughness = self.compute_roughness()
        if publish:
            self.publisher.publish(numpy_to_image(roughness, self.latest_header, '32FC1'))
        self.saver.update(roughness, self.latest_header, write_latest=write_latest)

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
            self.saver.save_final()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = BEVRoughnessNode()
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
