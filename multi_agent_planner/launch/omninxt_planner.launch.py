from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def launch_nodes(context, *args, **kwargs):
    import ast

    # Resolve launch arguments
    rob_id = int(LaunchConfiguration('id').perform(context))
    n_rob = int(LaunchConfiguration('n_rob').perform(context))
    start_state_str = LaunchConfiguration('start_state').perform(context)
    goal_position_str = LaunchConfiguration('goal_position').perform(context)

    # Convert to list of floats
    try:
        start_state = list(map(float, ast.literal_eval(start_state_str)))
        goal_position = list(map(float, ast.literal_eval(goal_position_str)))
    except Exception as e:
        raise RuntimeError(f"Failed to parse start_state or goal_position: {e}")

    use_vision_str = LaunchConfiguration('use_vision').perform(context)
    use_vision = use_vision_str.lower() in ['true', '1', 'yes']

    pointcloud_topic = LaunchConfiguration('pointcloud_topic').perform(context) 

    agent_frame = LaunchConfiguration('agent_frame').perform(context)
    swarm_frames_str = LaunchConfiguration('swarm_frames').perform(context)

    try:
        # Convert string representation of list "['a','b']" to python list
        swarm_frames = ast.literal_eval(swarm_frames_str)
    except Exception as e:
        raise RuntimeError(f"Failed to parse swarm_frames: {e}")

    # The other drones per frame mode (16 Dec 2026, the fleet's drone_launch.py.j2): relloc_agents are placed only through relloc
    # (their trajectories on /agent_<k>/traj_relloc from swarm_tf_node, waited for and avoided only while tracked_topic lists their
    # frame; gated_frames: the same drones for the map builder's cut), ignored_agents have no common frame (never avoided by
    # trajectory, never cut out of the depth). Empty: every agent shares this frame, as before.
    def _list(name):
        try:
            return list(ast.literal_eval(LaunchConfiguration(name).perform(context) or '[]'))
        except Exception as e:
            raise RuntimeError(f"Failed to parse {name}: {e}")
    relloc_agents = [int(k) for k in _list('relloc_agents')]
    ignored_agents = [int(k) for k in _list('ignored_agents')]
    agent_frames = [str(f) for f in _list('agent_frames')]
    gated_frames = [str(f) for f in _list('gated_frames')]
    tracked_topic = LaunchConfiguration('tracked_topic').perform(context)
    # (a parameter given as an empty list has no type in ROS 2: only the non-empty ones are passed)
    gate_agent = {k: v for k, v in (('relloc_agents', relloc_agents), ('ignored_agents', ignored_agents),
                                   ('agent_frames', agent_frames)) if v}
    if tracked_topic:
        gate_agent['tracked_topic'] = tracked_topic
    gate_mapper = {'gated_frames': gated_frames} if gated_frames else {}
    if tracked_topic and gated_frames:
        gate_mapper['tracked_topic'] = tracked_topic

    # Config file paths
    config_mapper = os.path.join(
        get_package_share_directory('mapping_util'),
        'config',
        'map_builder_default_config.yaml'
    )
    config_agent = os.path.join(
        get_package_share_directory('multi_agent_planner'),
        'config',
        'agent_omninxt_config.yaml'
    )

    # Optional flags
    voxel_grid_range = [10.0, 10.0, 4.0]
    voxel_size = 0.1   # 10-cm maps since 11 Dec 2026 (0.2 before)
    inflation_dist = 0.4
    min_points_per_voxel = 2   # points for a voxel to count as seen occupied: 2 on 10-cm maps (a quarter of a 20-cm voxel's 10)
    occupied_threshold = 1
    free_threshold = -1
    voxel_min_val = -2
    # a voxel's counter, +1 for each cloud with >= min_points_per_voxel points in it, -1 for each cloud whose ray crosses it, held in
    # [voxel_min_val, voxel_max_val]; occupied at >= occupied_threshold, free at <= free_threshold. With +2 (10 until 17 Dec 2026) a
    # voxel seen occupied is free again after 3 clearing clouds instead of 11; a free one (-2) is occupied after 3 clouds with points
    voxel_max_val = 2
    potential_dist = 0.6
    n_it_decomp = 72 # 42 for 0.3 voxel size
    potential_dist_max = 1.2
    potential_speed_max = 2.0
    # the map builder's free space: "rays" (a ray from a camera to every border voxel; the same maps as before 11 Dec 2026) or
    # "projective" (the rays' rules computed by projection, mapping_util free_space.hpp: 98-98.5 % of the voxels in the same class
    # as the rays in flight, faster on 10-cm maps). Rays on 10-cm maps, bench replay of the 8 Dec flight on nxt2 with the full stack:
    # 50.7 ms a cloud (median), the grid 129 ms after its depth cloud, with the rays on 4 threads (rays_threads) and the rest on 2
    free_space_method = 'rays'
    rays_threads = 4
    # the map builder's OpenMP threads (0: all 8 cores); with 2 the cloud's transform took 1.0 instead of 2.3 ms in the full stack
    # and the rays 9.9 instead of 7.5 ms, on 2 cores instead of 8 beside the real-time programs
    map_threads = 2
    use_mapping_util = True
    free_grid = False
    save_stats = True
    planner_active = False

    nodes = []

    # Mapping node
    if use_mapping_util:
        node_mapper = Node(
            package='mapping_util',
            executable='map_builder_node',
            name=f'map_builder_node_{rob_id}',
            parameters=[
                config_mapper,
                {'id': rob_id},
                {'voxel_grid_range': voxel_grid_range},
                {'voxel_size': voxel_size},
                {'inflation_dist': inflation_dist},
                {'min_points_per_voxel': min_points_per_voxel},
                {'occupied_threshold': occupied_threshold},
                {'free_threshold': free_threshold},
                {'voxel_min_val': voxel_min_val},
                {'voxel_max_val': voxel_max_val},
                {'n_it_decomp': n_it_decomp},
                {'potential_dist': potential_dist},
                {'potential_dist_max': potential_dist_max},
                {'potential_speed_max': potential_speed_max},
                {'free_space_method': free_space_method},
                {'map_threads': map_threads},
                {'rays_threads': rays_threads},
                {'free_grid': free_grid},
                {'use_vision': use_vision},
                {'pointcloud_topic': pointcloud_topic},
                {'agent_frame': agent_frame},
                *([{'swarm_frames': swarm_frames}] if swarm_frames else []),  # an empty list has no type in ROS 2
                {'filter_radius': 0.45},
                # the other drones' points: a sphere of 0.30 + 0.05 d m (d their distance), at most 0.55 m (d = 5 m, the map's
                # horizontal reach); graded on the 17 Dec 2026 flights with relloc placement (map_builder.cpp)
                {'drone_sphere_radius': 0.30},
                {'drone_sphere_radius_per_m': 0.05},
                {'drone_sphere_radius_max': 0.55},
                {'save_stats': save_stats},
                gate_mapper
            ],
            # prefix=['xterm -fa default -fs 10 -xrm "XTerm*selectToClipboard: true" -e gdb -ex run --args'],
            # prefix=['xterm -fa default -fs 10 -hold -e'],
            output='screen',
            emulate_tty=True,
        )
        nodes.append(node_mapper)

    # Agent node
    node_agent = Node(
        package='multi_agent_planner',
        executable='agent_node',
        name=f'agent_node_{rob_id}',
        parameters=[
            config_agent,
            {'state_ini': start_state},
            {'n_rob': n_rob},
            {'id': rob_id},
            {'goal': goal_position},
            {'use_mapping_util': use_mapping_util},
            {'planner_active': planner_active},
            {'save_stats': save_stats},
            gate_agent
        ],
        prefix=['chrt -f 50'],
        # prefix=['xterm -fa default -fs 10 -xrm "XTerm*selectToClipboard: true" -e gdb -ex run --args'],
        # prefix=['xterm -fa default -fs 10 -hold -e'],
        output='screen',
        emulate_tty=True,
    )
    nodes.append(node_agent)

    return nodes

def generate_launch_description():
    ld = LaunchDescription()

    # Declare launch arguments
    ld.add_action(DeclareLaunchArgument('n_rob', default_value='1'))
    ld.add_action(DeclareLaunchArgument('id', default_value='0'))
    ld.add_action(DeclareLaunchArgument(
        'start_state',
        default_value='[0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0]'
    ))
    ld.add_action(DeclareLaunchArgument(
        'goal_position',
        default_value='[1.0,1.0,1.0]'
    ))
    ld.add_action(DeclareLaunchArgument(
        'use_vision',
        default_value='False',
        description='Whether to use real vision (DepthEstimation) or simulation'
    ))
    ld.add_action(DeclareLaunchArgument(
        'pointcloud_topic',
        default_value='/depth/pointcloud/combined',
        description='Topic name for the input pointcloud when use_vision is True'
    ))
    ld.add_action(DeclareLaunchArgument('agent_frame', default_value='agent_0'))
    ld.add_action(DeclareLaunchArgument('swarm_frames', default_value="['agent_0']"))
    for name in ('relloc_agents', 'ignored_agents', 'agent_frames', 'gated_frames'):
        ld.add_action(DeclareLaunchArgument(name, default_value='[]'))
    ld.add_action(DeclareLaunchArgument('tracked_topic', default_value=''))

    # Add node actions via opaque function
    ld.add_action(OpaqueFunction(function=launch_nodes))

    # to call this function use the syntax:
    # ros2 launch multi_agent_planner swarm_launch.py \
    # n_rob:=5 \
    # id:=0 \
    # start_state:="[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]" \
    # goal_position:="[5.0, 5.0, 1.0]"

    return ld

