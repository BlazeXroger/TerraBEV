from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    default_params = PathJoinSubstitution([
        FindPackageShare('bev_terrain_perception'),
        'config',
        'bev_terrain.yaml',
    ])

    params_file = LaunchConfiguration('params_file')
    pointcloud_topic = LaunchConfiguration('pointcloud_topic')
    target_frame = LaunchConfiguration('target_frame')
    save_dir = LaunchConfiguration('save_dir')

    common_overrides = {
        'save_dir': save_dir,
    }

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params,
            description='ROS 2 parameter YAML for all BEV nodes',
        ),
        DeclareLaunchArgument(
            'pointcloud_topic',
            default_value='/zed/zed_node/points',
            description='Input ZED PointCloud2 topic',
        ),
        DeclareLaunchArgument(
            'target_frame',
            default_value='odom',
            description='Fixed frame in which terrain is accumulated',
        ),
        DeclareLaunchArgument(
            'save_dir',
            default_value='~/bev_maps',
            description='Directory for latest/final quantitative maps',
        ),

        Node(
            package='bev_terrain_perception',
            executable='bev_height_node',
            name='bev_height_node',
            output='screen',
            parameters=[
                params_file,
                {
                    **common_overrides,
                    'pointcloud_topic': pointcloud_topic,
                    'target_frame': target_frame,
                },
            ],
        ),
        Node(
            package='bev_terrain_perception',
            executable='bev_derivatives_node',
            name='bev_derivatives_node',
            output='screen',
            parameters=[params_file, common_overrides],
        ),
        Node(
            package='bev_terrain_perception',
            executable='bev_roughness_node',
            name='bev_roughness_node',
            output='screen',
            parameters=[params_file, common_overrides],
        ),
        Node(
            package='bev_terrain_perception',
            executable='bev_residual_height_node',
            name='bev_residual_height_node',
            output='screen',
            parameters=[params_file, common_overrides],
        ),
    ])
