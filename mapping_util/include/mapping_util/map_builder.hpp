#ifndef MAPPING_UTIL_MAP_BUILDER_CLASS_H_
#define MAPPING_UTIL_MAP_BUILDER_CLASS_H_

#include "geometry_msgs/msg/point.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "path_tools.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "visualization_msgs/msg/marker_array.hpp"
#include "voxel_grid.hpp"
#include <chrono>
#include <cmath>
#include <env_builder_msgs/msg/voxel_grid_stamped.hpp>
#include <env_builder_msgs/srv/get_voxel_grid.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <omp.h>
#include <pcl/common/transforms.h>
#include <pcl_conversions/pcl_conversions.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <stdlib.h>
#include <string>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <vector>

// Include the service for real vision
#include "depth_estimation_ros2/msg/camera_info.hpp"
#include "depth_estimation_ros2/srv/get_camera_info.hpp"
#include "free_space.hpp"
#include "grid_passes.hpp"
#include <memory>

namespace mapping_util {
class MapBuilder : public ::rclcpp::Node {
public:
  MapBuilder();

private:
  /*-------------- methods ---------------*/
  void DeclareRosParameters();
  void InitializeRosParameters();

  void EnvironmentVoxelGridCallback(
      const ::env_builder_msgs::msg::VoxelGridStamped::SharedPtr vg_msg);

  void PointCloudCallback(const ::sensor_msgs::msg::PointCloud2::SharedPtr msg);

  ::voxel_grid_util::VoxelGrid
  MergeVoxelGrids(const ::voxel_grid_util::VoxelGrid &vg_old,
                  const ::voxel_grid_util::VoxelGrid &vg_new);

  // Sim Raycaster
  void RaycastAndClear(::voxel_grid_util::VoxelGrid &vg,
                       const ::Eigen::Vector3d &start);

  // Vision Raycaster - clears visible voxels in vg_obstacles, then updates
  // vg_curr_
  void RaycastAndClearVision(int8_t *data, const ::Eigen::Vector3i &dim,
                             const ::Eigen::Vector3d &start);

  void SetUncertainToUnknown(::voxel_grid_util::VoxelGrid &vg);

  // Sim ClearLine
  void ClearLine(::voxel_grid_util::VoxelGrid &vg,
                 ::voxel_grid_util::VoxelGrid &vg_final,
                 const ::Eigen::Vector3d &start, const ::Eigen::Vector3d &end);

  // Vision ClearLine - marks cleared voxels as free in vg_obstacles
  void ClearLineVision(::voxel_grid_util::VoxelGrid &vg_obstacles,
                       const ::Eigen::Vector3d &start,
                       const ::Eigen::Vector3d &end);

  void ClearVoxelsCenter();
  void TfCallback(const ::tf2_msgs::msg::TFMessage::SharedPtr msg);

  void SaveAndDisplayCompTime(::std::vector<double> &comp_time,
                              ::std::string &filename);

  void DisplayCompTime(::std::vector<double> &comp_time);

  void PublishFrustum(const ::geometry_msgs::msg::TransformStamped &tf_stamped);
  void OnShutdown();

  /*-------------- member variables ---------------*/
  ::std::string env_vg_topic_;
  ::std::string pointcloud_topic_;
  int id_;
  ::std::vector<double> voxel_grid_range_;
  double voxel_size_;
  ::std::string world_frame_;
  ::std::string agent_frame_;
  bool free_grid_;
  int min_points_per_voxel_;
  int voxel_min_val_;
  int voxel_max_val_;
  int occupied_threshold_;
  int free_threshold_;
  double inflation_dist_;
  double potential_dist_;
  double potential_dist_max_;
  double potential_speed_max_;
  double potential_pow_;
  double fov_x_, fov_y_, fov_y_offset_, frustum_length_;
  bool limited_fov_;

  // New Parameters
  bool use_vision_;
  bool save_stats_; // Flag to enable saving
  std::vector<std::string> swarm_frames_;
  // the drones placed only through relloc (16 Dec 2026): cut out of the cloud only while swarm_tf_node's tracked set (tracked_topic,
  // fresh within tracked_timeout_s) holds them, and only in clouds taken since they joined it (tf2 would interpolate across the gap
  // before); otherwise their points stay, as an obstacle
  std::vector<std::string> gated_frames_;
  std::string tracked_topic_;
  double tracked_timeout_s_ = 0.5;
  std::mutex tracked_mtx_;
  std::map<std::string, double> tracked_since_;  // frame -> when it joined the set (absent: not in it)
  double tracked_time_ = -1e18;                  // the set's last message
  ::rclcpp::Subscription<::std_msgs::msg::String>::SharedPtr tracked_sub_;
  void TrackedCallback(const ::std_msgs::msg::String::SharedPtr msg);
  bool CutDrone(const std::string &frame, double cloud_stamp);
  bool drone_filter_sphere_ = true;
  double drone_sphere_radius_ = 0.35;
  double drone_sphere_radius_per_m_ = 0.0;  // radius = drone_sphere_radius_ + this * distance, capped by
  double drone_sphere_radius_max_ = 0.0;    // this when > 0
  double filter_radius_;
  double drone_depth_min_, drone_depth_max_;

  ::rclcpp::Subscription<::env_builder_msgs::msg::VoxelGridStamped>::SharedPtr
      voxel_grid_sub_;
  ::rclcpp::Subscription<::sensor_msgs::msg::PointCloud2>::SharedPtr
      pointcloud_sub_;

  ::rclcpp::Client<::depth_estimation_ros2::srv::GetCameraInfo>::SharedPtr
      camera_info_client_;

  ::std::shared_ptr<::tf2_ros::Buffer> tf_buffer_;
  ::std::shared_ptr<::tf2_ros::TransformListener> tf_listener_;
  ::rclcpp::Subscription<::tf2_msgs::msg::TFMessage>::SharedPtr tf_subscriber_;
  ::rclcpp::Publisher<::env_builder_msgs::msg::VoxelGridStamped>::SharedPtr
      voxel_grid_pub_;
  ::rclcpp::Publisher<::std_msgs::msg::String>::SharedPtr health_pub_;
  ::rclcpp::Publisher<::visualization_msgs::msg::MarkerArray>::SharedPtr
      frustum_pub_;

  ::std::vector<double> pos_curr_;
  ::Eigen::Matrix3d rot_mat_cam_;
  bool first_transform_received_;
  ::voxel_grid_util::VoxelGrid voxel_grid_curr_;
  ::std::mutex pos_mutex_;

  std::vector<depth_estimation_ros2::msg::CameraInfo> cameras_;
  std::vector<Eigen::Isometry3d> cameras_in_local_grid_;

  // the free space of a cloud (free_space_method: "rays" or "projective", free_space.hpp), the map builder's OpenMP threads
  // (map_threads, 0 = OpenMP's default) and the planner's grid by separable passes where NEON is there (grid_passes.hpp)
  bool free_space_projective_ = false;
  int map_threads_ = 0;
  int rays_threads_ = 0;   // the rays' threads (rays_threads; 0 = map_threads)
  fs::FreeRaysProj free_proj_;
  // the point cloud callback's work buffers, kept from cloud to cloud: the transformed cloud (3.3 MB on the F7 clouds), the point
  // counters (all points, the other drones' points) and the rays' stop grid (a 10-cm grid each 400 KB); they were allocated and zeroed
  // anew for every cloud
  std::vector<float> cloud_buf_;
  std::vector<int8_t> accum_buf_, drone_buf_, stop_buf_;
#if defined(MAPPING_UTIL_GRID_PASSES)
  std::unique_ptr<grid::PostCtx> grid_post_;
  bool grid_passes_off_ = false;
#endif

  // --- TIMING VECTORS ---
  // Vision pipeline timing (detailed)
  ::std::vector<double>
      pcl_transform_comp_time_; // PCL fromROSMsg + transformPointCloud
  ::std::vector<double>
      point_counting_comp_time_; // Swarm filtering & point counting loop
  ::std::vector<double> obstacle_map_comp_time_;  // Obstacle map creation loop
  ::std::vector<double> camera_update_comp_time_; // Camera pose updates
  ::std::vector<double> threshold_comp_time_;     // Thresholding loop
  ::std::vector<double> shift_comp_time_;         // Grid shift logic

  // Existing timing vectors
  ::std::vector<double> raycast_comp_time_;
  ::std::vector<double> merge_comp_time_;
  ::std::vector<double> uncertain_comp_time_;
  ::std::vector<double> inflate_comp_time_;
  ::std::vector<double> potential_field_comp_time_;
  ::std::vector<double> dyn_obst_field_comp_time_;
  ::std::vector<double> tot_comp_time_;
};

::voxel_grid_util::VoxelGrid
ConvertVGMsgToVGUtil(::env_builder_msgs::msg::VoxelGrid &vg_msg);

::env_builder_msgs::msg::VoxelGrid
ConvertVGUtilToVGMsg(::voxel_grid_util::VoxelGrid &vg);
} // namespace mapping_util
#endif
