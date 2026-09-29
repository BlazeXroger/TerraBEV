import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/srivatsan/bev_terrain_perception/install/bev_terrain_perception'
