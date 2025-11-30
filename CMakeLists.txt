cmake_minimum_required(VERSION 3.8)
project(ur_sim)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(xacro REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(geometry_msgs REQUIRED)

find_package(moveit_core REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(robot_model_loader)

find_package(linkattacher_msgs REQUIRED)  
find_package(ros2_linkattacher REQUIRED)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()


add_executable(test_ik src/test_ik.cpp)
ament_target_dependencies(test_ik rclcpp moveit_ros_planning_interface sensor_msgs geometry_msgs)

add_executable(pick_place src/pick_place.cpp)
ament_target_dependencies(pick_place rclcpp moveit_ros_planning_interface sensor_msgs geometry_msgs linkattacher_msgs ros2_linkattacher)

add_executable(test_ik_collision_obj src/test_ik_collision_obj.cpp)
ament_target_dependencies(test_ik_collision_obj rclcpp moveit_ros_planning_interface sensor_msgs geometry_msgs)

add_executable(generate_ur5_samples src/generate_ur5_samples.cpp)
ament_target_dependencies(generate_ur5_samples rclcpp)

add_executable(generate_q_p_model src/generate_q_p_model.cpp)
ament_target_dependencies(generate_q_p_model rclcpp moveit_core moveit_ros_planning_interface geometry_msgs)

add_executable(generate_q_p_meas_model src/generate_q_p_meas_model.cpp)
ament_target_dependencies(generate_q_p_meas_model
  rclcpp
  moveit_core
  moveit_ros_planning
  moveit_ros_planning_interface
)

add_executable(lm_calib src/lm_calib.cpp)
ament_target_dependencies(lm_calib
    rclcpp
    moveit_ros_planning
    moveit_ros_planning_interface
    moveit_core
)

add_executable(lm_calib1 src/lm_calib1.cpp)
ament_target_dependencies(lm_calib1
    rclcpp
    moveit_ros_planning
    moveit_ros_planning_interface
    moveit_core
)

add_executable(lm_calib2 src/lm_calib2.cpp)
ament_target_dependencies(lm_calib2
    rclcpp
    moveit_ros_planning
    moveit_ros_planning_interface
    moveit_core
)

install (DIRECTORY launch urdf config meshes worlds rviz 
  DESTINATION share/${PROJECT_NAME})


install(TARGETS 
  test_ik 
  test_ik_collision_obj
  pick_place
  generate_ur5_samples
  generate_q_p_model
  generate_q_p_meas_model
  lm_calib
  lm_calib1
  lm_calib2
  DESTINATION lib/${PROJECT_NAME}/
)
ament_package()