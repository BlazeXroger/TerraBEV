from glob import glob
from setuptools import find_packages, setup

package_name = 'bev_terrain_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Srivatsan',
    maintainer_email='user@example.com',
    description='Persistent multi-representation BEV terrain perception from ZED PointCloud2.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'bev_height_node = bev_terrain_perception.bev_height_node:main',
            'bev_derivatives_node = bev_terrain_perception.bev_derivatives_node:main',
            'bev_roughness_node = bev_terrain_perception.bev_roughness_node:main',
            'bev_residual_height_node = bev_terrain_perception.bev_residual_height_node:main',
        ],
    },
)
