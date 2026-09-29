#!/usr/bin/env python3

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from .bev_common import (
    LatestMapSaver,
    image_to_numpy,
    metric_xy_grids,
    numpy_to_image,
    robust_plane_residual,
)


class BEVResidualHeightNode(Node):
    """
    Terrain-normalized height map:

        residual(x,y) = height(x,y) - robust_background_plane(x,y)

    Negative residuals therefore remain negative-terrain cues even when the
    entire observed surface is globally inclined.
    """

    def __init__(self):
        super().__init__('bev_residual_height_node')

        self.declare_parameter('height_topic', '/bev_height')
        self.declare_parameter('resolution', 0.10)
        self.declare_parameter('x_min', -20.0)
        self.declare_parameter('y_min', -20.0)
        self.declare_parameter('fit_iterations', 5)
        self.declare_parameter('min_fit_points', 20)
        self.declare_parameter('update_rate_hz', 3.0)

        self.declare_parameter('save_dir', '~/bev_maps')
        self.declare_parameter('save_latest', True)
        self.declare_parameter('save_final', True)
        self.declare_parameter('save_preview', False)
        self.declare_parameter('save_every_n_updates', 15)

        self.height_topic = str(self.get_parameter('height_topic').value)
        self.resolution = float(self.get_parameter('resolution').value)
        self.x_min = float(self.get_parameter('x_min').value)
        self.y_min = float(self.get_parameter('y_min').value)
        self.fit_iterations = int(self.get_parameter('fit_iterations').value)
        self.min_fit_points = int(self.get_parameter('min_fit_points').value)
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
        self.publisher = self.create_publisher(
            Image,
            '/bev_residual_height',
            qos_profile_sensor_data,
        )

        self.saver = LatestMapSaver(
            self.save_dir,
            'bev_residual_height',
            {
                'resolution_m_per_cell': self.resolution,
                'x_min_m': self.x_min,
                'y_min_m': self.y_min,
                'units': 'm',
                'definition': 'height - robust fitted terrain plane',
            },
            **saver_kwargs,
        )

        self.latest_height = None
        self.latest_header = None
        self.x_grid = None
        self.y_grid = None
        self.grid_shape = None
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

        if self.grid_shape != self.latest_height.shape:
            self.x_grid, self.y_grid = metric_xy_grids(
                self.latest_height.shape,
                self.resolution,
                self.x_min,
                self.y_min,
            )
            self.grid_shape = self.latest_height.shape

    def compute_residual(self):
        return robust_plane_residual(
            self.latest_height,
            self.x_grid,
            self.y_grid,
            iterations=self.fit_iterations,
            min_points=self.min_fit_points,
        )

    def process_latest(self, publish=True, write_latest=False):
        if self.latest_height is None or self.latest_header is None:
            return

        residual, coeff, inlier_fraction = self.compute_residual()
        extra = {
            'plane_a': float(coeff[0]),
            'plane_b': float(coeff[1]),
            'plane_c': float(coeff[2]),
            'fit_inlier_fraction': float(inlier_fraction),
        }

        if publish:
            self.publisher.publish(
                numpy_to_image(residual, self.latest_header, '32FC1')
            )
        self.saver.update(
            residual,
            self.latest_header,
            extra_metadata=extra,
            write_latest=write_latest,
        )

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
    node = BEVResidualHeightNode()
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
