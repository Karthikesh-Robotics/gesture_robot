import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, Command, TextSubstitution
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    package_name = "gesture_robot"
    pkg_gesture_robot = get_package_share_directory(package_name)
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')
    
    # Launch arguments
    sim_time_arg = DeclareLaunchArgument(
        'use_sim_time', default_value='True',
        description='Use simulation clock'
    )
    
    world_arg = DeclareLaunchArgument(
        'world', default_value='world.sdf',
        description='Gazebo world file to load'
    )
    
    model_arg = DeclareLaunchArgument(
        'model', default_value='robot.urdf',
        description='URDF model to load'
    )
    
    # URDF file path
    urdf_file_path = PathJoinSubstitution([
        pkg_gesture_robot,
        "urdf",
        LaunchConfiguration('model')
    ])
    
    # Gazebo simulator launch
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py'),
        ),
        launch_arguments={
            'gz_args': [
                PathJoinSubstitution([
                    pkg_gesture_robot,
                    'worlds',
                    LaunchConfiguration('world')
                ]),
                TextSubstitution(text=' -r -v -v1')
            ],
            'on_exit_shutdown': 'true'
        }.items()
    )
    
    # Robot state publisher node
    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[
            {
                'robot_description': Command(['xacro', ' ', urdf_file_path]),
                'use_sim_time': LaunchConfiguration('use_sim_time')
            }
        ],
        remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')]
    )
    
    # Spawn robot in Gazebo
    spawn_urdf_node = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-name", "my_robot",
            "-topic", "robot_description",
            "-x", "0.0", "-y", "0.0", "-z", "0.5", "-Y", "0"
        ],
        output="screen",
        parameters=[{'use_sim_time': LaunchConfiguration('use_sim_time')}]
    )
    
    # Gazebo-ROS bridge
    bridge_params = os.path.join(pkg_gesture_robot, 'config', 'gz_bridge.yaml')
    gz_bridge_node = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            '--ros-args', '-p', f'config_file:={bridge_params}',
        ],
        parameters=[{'use_sim_time': LaunchConfiguration('use_sim_time')}]
    )
    
    return LaunchDescription([
        sim_time_arg,
        world_arg,
        model_arg,
        gazebo_launch,
        robot_state_publisher_node,
        spawn_urdf_node,
        gz_bridge_node
    ])
