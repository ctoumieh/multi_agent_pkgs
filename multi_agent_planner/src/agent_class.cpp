#include "agent_class.hpp"
#include <cstdlib>
#include <algorithm>
#include "poly_overlap.hpp"
#include <sstream>

namespace multi_agent_planner {
Agent::Agent()
    : ::rclcpp::Node("agent_node"), env_(true), model_(InitializeGurobi(env_)) {
  // declare connection parameters
  DeclareRosParameters();

  // get parameters from file
  InitializeRosParameters();

  // initialize MPC/MIQP parameters
  InitializePlannerParameters();

  // initialize the safety planes client.
  if (use_safety_planes_) {
    planes_client_ =
        this->create_client<swarmnxt_msgs::srv::GetPlanes>("/get_planes");
    RequestSafetyPlanes();
  }

  // intialize random variables
  gen_ = ::std::make_unique<std::mt19937>(id_);
  dis_ = ::std::uniform_real_distribution<>(0.0, 1.0);

  // set initial yaw angle to 0
  yaw_ = 0;

  // set up a callback to execute code on shutdown
  on_shutdown(::std::bind(&Agent::OnShutdown, this));

  // initialize trajectory mutexes
  ::std::vector<::std::mutex> mutex_vec(n_rob_);
  traj_other_mtx_.swap(mutex_vec);

  // initialize trajectories of other agents
  traj_other_agents_.resize(n_rob_);
  traj_other_agents_queue_.resize(n_rob_);

  // initialize communication latency of other agents
  com_latency_ms_.resize(n_rob_);

  // create gurobi model
  CreateGurobiModel();

  // create prefix for publishers topic name
  ::std::string topic_name = topic_name_ + "_" + ::std::to_string(id_);

  // create publisher to publish the full generated path
  traj_full_pub_ =
      create_publisher<::multi_agent_planner_msgs::msg::Trajectory>(
          topic_name + "/traj_full", 10);

  // create publisher to publish the generated trajectory
  traj_pub_ = create_publisher<::nav_msgs::msg::Path>(topic_name + "/traj", 10);

  // create publisher to publish the reference trajectory
  traj_ref_pub_ =
      create_publisher<::nav_msgs::msg::Path>(topic_name + "/traj_ref", 10);

  // create publisher to publish the generated path
  path_pub_ = create_publisher<::nav_msgs::msg::Path>(topic_name + "/path", 10);

  // create publisher to publish the traversed trajectory so far
  traj_hist_pub_ =
      create_publisher<::nav_msgs::msg::Path>(topic_name + "/traj_hist", 10);

  // create publisher to publish the polyhedra
  poly_pub_ = create_publisher<::visualization_msgs::msg::MarkerArray>(
      topic_name + "/polyhedra_markers", 10);

  // create publisher to publish the seeds of the polyhedra
  seeds_pub_ = create_publisher<::sensor_msgs::msg::PointCloud2>(
      topic_name + "/seeds", 10);

  // create publisher to publish the current position
  pos_pub_ = create_publisher<::visualization_msgs::msg::Marker>(
      topic_name + "/position", 10);
  tf_broadcaster_ = ::std::make_shared<::tf2_ros::TransformBroadcaster>(this);

  // create subscriber vector to other agents
  CreateTrajectorySubsriberVector();
  if (!tracked_topic_.empty()) {
    tracked_sub_ = create_subscription<::std_msgs::msg::String>(
        tracked_topic_, 10, [this](const ::std_msgs::msg::String::SharedPtr msg) { this->TrackedCallback(msg); });
  }

  // create publisher for health
  health_pub_ = create_publisher<::std_msgs::msg::String>("/drone_health", 10);

  // initialize voxel grid publishers
  voxel_grid_occ_pub_ = create_publisher<::sensor_msgs::msg::PointCloud2>(
      topic_name + "/voxel_grid_occ", 10);
  voxel_grid_free_pub_ = create_publisher<::sensor_msgs::msg::PointCloud2>(
      topic_name + "/voxel_grid_free", 10);
  voxel_grid_unk_pub_ = create_publisher<::sensor_msgs::msg::PointCloud2>(
      topic_name + "/voxel_grid_unk", 10);

  // initialize voxel grid client
  voxel_grid_client_ = create_client<::env_builder_msgs::srv::GetVoxelGrid>(
      get_grid_service_name_);

  // if use_mapping_util_ create subscriber otherwise create timer to get the
  // voxel grid from env_builder
  if (use_mapping_util_) {
    ::std::string vg_sub_topic =
        "agent_" + ::std::to_string(id_) + "/voxel_grid";
    voxel_grid_sub_ =
        create_subscription<::env_builder_msgs::msg::VoxelGridStamped>(
            vg_sub_topic, 10,
            ::std::bind(&Agent::MappingUtilVoxelGridCallback, this,
                        ::std::placeholders::_1));

  } else {
    voxel_service_timer_ = create_wall_timer(
        ::std::chrono::milliseconds(int(voxel_grid_update_period_ * 1e3)),
        ::std::bind(&Agent::GetVoxelGridAsync, this));
  }

  // create a goal subscriber
  ::std::string goal_sub_topic = "agent_" + ::std::to_string(id_) + "/goal";
  goal_sub_ = create_subscription<::geometry_msgs::msg::PointStamped>(
      goal_sub_topic, 10,
      ::std::bind(&Agent::GoalCallback, this, ::std::placeholders::_1));

  ::std::string start_planning_topic =
      "agent_" + ::std::to_string(id_) + "/start_planning";
  start_planning_sub_ =
      create_subscription<::multi_agent_planner_msgs::msg::StartPlanning>(
          start_planning_topic, 10,
          ::std::bind(&Agent::StartPlanningCallback, this,
                      ::std::placeholders::_1));

  ::std::string stop_planning_topic =
      "agent_" + ::std::to_string(id_) + "/stop_planning";
  stop_planning_sub_ =
      create_subscription<::multi_agent_planner_msgs::msg::StopPlanning>(
          stop_planning_topic, 10,
          ::std::bind(&Agent::StopPlanningCallback, this,
                      ::std::placeholders::_1));

  // create state subscriber
  state_actual_predicted_.resize(n_x_, 0.0);
  vlp_position_.resize(3, 0.0);
  vlp_velocity_.resize(3, 0.0);
  vlp_timestamp_us_ = 0;

  if (use_state_estimate_) {
    auto qos = rclcpp::QoS(10).best_effort();
    vlp_sub_ = this->create_subscription<px4_msgs::msg::VehicleLocalPosition>(
        "/fmu/out/vehicle_local_position", qos,
        std::bind(&Agent::VehicleLocalPositionCallback, this,
                  std::placeholders::_1));
    RCLCPP_INFO(
        this->get_logger(),
        "Subscribed to /fmu/out/vehicle_local_position for state correction");
  }

  // seed random noise generator for the contoller inaccuracy simulator
  rng_.seed(std::random_device{}());

  // launch path planning thread
  path_planning_thread_ = ::std::thread(&Agent::UpdatePath, this);

  // launch trajectory planning (MIQP) thread
  traj_planning_thread_ = ::std::thread(&Agent::TrajPlanningIteration, this);
}

void Agent::TrajPlanningIteration() {
  // Set the thread priority to highest
  struct sched_param param;
  param.sched_priority = sched_get_priority_max(SCHED_FIFO);
  int err_code = pthread_setschedparam(pthread_self(), SCHED_FIFO, &param);
  if (err_code == 0) {
    ::std::cout << "Thread priority set to highest for the "
                   "TrajPlanningIteration thread."
                << ::std::endl;
  } else {
    ::std::cerr << "Failed to set thread priority error code: " << err_code
                << ::std::endl;
  }

  // set trajectory planning period
  double traj_planning_period_ms = step_plan_ * dt_ * 1e3;

  // initialize the current state
  state_curr_ = state_ini_;

  // initialize the current trajectory
  for (int i = 0; i < n_hor_ + 1; i++) {
    traj_curr_.push_back(state_curr_);
  }
  traj_prev_ = traj_curr_;

  // wait for the planning period until the first path is generated
  while (!path_ready_) {
    if (planner_verbose_) {
      RCLCPP_INFO(get_logger(),
                  "trajectory thread: waiting for path to be ready");
    }
    // publish current position which uses state_curr_
    PublishCurrentPosition();

    // sleep for the planning period
    ::std::this_thread::sleep_for(
        ::std::chrono::milliseconds(int(traj_planning_period_ms)));
  }

  // while ros is running, compute trajectory at a constant frequency
  while (::rclcpp::ok()) {
    // the planning is inactive, sleep then skip to the next iteration
    if (!planning_active_) {
      // sleep for the planning period
      ::std::this_thread::sleep_for(
          ::std::chrono::milliseconds(int(traj_planning_period_ms)));
      continue;
    }

    // cpu clock start
    clock_t t_start_cpu = clock();

    // wall clock start
    auto t_start_wall = ::std::chrono::high_resolution_clock::now();
    auto duration_since_epoch = t_start_wall.time_since_epoch();
    double seconds =
        std::chrono::duration<double>(duration_since_epoch).count() +
        dt_ * step_plan_;
    planning_start_time_hist_.push_back(seconds);

    // save the received trajectories
    for (int i = 0; i < n_rob_; i++) {
      traj_other_mtx_[i].lock();
      traj_other_agents_[i] = traj_other_agents_queue_[i];
      traj_other_mtx_[i].unlock();
    }
    // the agents this step waits for and avoids; the others' trajectories are left out (an empty one is skipped everywhere)
    UpdateTrackedPeers();
    for (int i = 0; i < n_rob_; i++) {
      if (i != id_ && !tracked_now_[i]) {
        traj_other_agents_[i] = ::multi_agent_planner_msgs::msg::Trajectory();
      }
    }

    // check if we received the other trajectories on time
    CheckOthersTrajectories();

    /* std::cout << "id_: " << id_ << " skip_planning_: " << skip_planning_ */
    /*           << std::endl; */
    if (!skip_planning_) {
      // generate safe corridor
      GenerateSafeCorridor();

      // add safe corridor constraints with other agent constraints
      GenerateTimeAwareSafeCorridor();

      // generate reference trajectory based on the last generated path
      GenerateReferenceTrajectory();

      // solve optimization problem and save the result to member variables
      SolveOptimizationProblem();

      // compute yaw angle to look in the direction of travel
      ComputeYawAngle();

      // check if we need to increment the reference path
      CheckReferenceTrajIncrement();
    }

    // save cpu computation time
    comp_time_tot_.push_back((double)(clock() - t_start_cpu) / CLOCKS_PER_SEC *
                             1e3);

    /* save wall computation time which includes publishing time */
    // compute wall computation time
    auto t_end_wall = ::std::chrono::high_resolution_clock::now();
    double traj_comp_time_wall_ms =
        ::std::chrono::duration_cast<::std::chrono::nanoseconds>(t_end_wall -
                                                                 t_start_wall)
            .count();
    // convert from nano to milliseconds
    traj_comp_time_wall_ms *= 1e-6;
    // save wall computation time
    comp_time_tot_wall_.push_back(traj_comp_time_wall_ms);
    if (::std::getenv("PLANNER_DIAG"))
      ::std::cout << "STEP id " << id_ << " wall_ms " << traj_comp_time_wall_ms << " skipped " << skip_planning_ << ::std::endl;

    // keep the previous trajectory if the computation time is bigger than the
    // planning period and update the planning start time accordingly
    UpdateCurrentTrajectory();

    // publish the full generated trajectory for other agents
    PublishTrajectoryFull();

    /* sleep for the remaining time (the remainder of the modulo of the clock
    with the planning period is the sleeping time) */
    // get the clock now
    auto t_wall = ::std::chrono::high_resolution_clock::now();
    // get the time in milliseconds
    long long t_wall_ms =
        ::std::chrono::duration_cast<std::chrono::milliseconds>(
            t_wall.time_since_epoch())
            .count();
    // compute the remaining time by modulo with the planning iteration
    double remaining_sleep_time_ms =
        (dt_ * step_plan_ * 1e3) - t_wall_ms % int(dt_ * step_plan_ * 1e3);

    // sleep thread
    ::std::this_thread::sleep_for(
        ::std::chrono::milliseconds(int(remaining_sleep_time_ms)));

    // update current state according to step_plan_ which indicates how many
    // MPC steps to skip (in case no external simulator)
    t_wall = ::std::chrono::high_resolution_clock::now();
    t_wall_ms = ::std::chrono::duration_cast<std::chrono::milliseconds>(
                    t_wall.time_since_epoch())
                    .count();

    // if the first iteration of the optimization didn't fail
    if (traj_curr_.size() > 0) {
      state_curr_.clear();
      for (int i = 0; i < n_x_; i++) {
        state_curr_.push_back(traj_curr_[step_plan_][i]);
      }
    }

    // out of the start box: its unknown voxels are no longer cleared in the maps that follow
    if (init_clear_active_ && state_ini_.size() >= 3 && state_curr_.size() >= 3) {
      const double dx = state_curr_[0] - state_ini_[0], dy = state_curr_[1] - state_ini_[1],
                   dz = state_curr_[2] - state_ini_[2];
      if (::std::abs(dx) > kInitClearXY || ::std::abs(dy) > kInitClearXY || ::std::abs(dz) > kInitClearZ) {
        init_clear_active_ = false;
        RCLCPP_INFO(get_logger(), "left the start box (%+.2f, %+.2f, %+.2f m from the start): its unknown voxels stay unknown from now on",
                    dx, dy, dz);
      }
    }

    state_hist_stamp_.push_back(double(t_wall_ms) * 1e-3);

    // save the current state
    state_hist_.push_back(state_curr_);

    /* publish for rviz visualization */
    // publish current position
    PublishCurrentPosition();
    // publish the generated trajectory for rviz visualization
    PublishTrajectory();
    // publish the generated path
    PublishReferencePath();
    // publish the polyhedra seeds
    PublishPolyhedraSeeds();
    // publish the polyhedra
    PublishPolyhedra();
    // publish the traversed trajectory so far
    PublishTrajectoryHistory();
  }
}

void Agent::UpdatePath() {
  // while no voxel grid has been received, wait for the path planning period
  while (!voxel_grid_ready_) {
    if (planner_verbose_) {
      RCLCPP_INFO(get_logger(),
                  "path thread: waiting for voxel grid to be ready");
    }
    ::std::this_thread::sleep_for(
        ::std::chrono::milliseconds(int(10 * path_planning_period_ * 1e3)));
  }

  // while ros is running, plan a path at a constant frequency
  while (::rclcpp::ok()) {
    // the planning is inactive, sleep then skip to the next iteration
    if (!planning_active_) {
      // sleep for the planning period
      ::std::this_thread::sleep_for(
          ::std::chrono::milliseconds(int(10 * path_planning_period_ * 1e3)));
      continue;
    }

    // cpu clock start
    clock_t t_start_cpu = clock();

    // wall clock start
    auto t_start_wall = ::std::chrono::high_resolution_clock::now();
    // copy voxel grid before modifications
    voxel_grid_mtx_.lock();
    ::voxel_grid_util::VoxelGrid vg_util = voxel_grid_;
    voxel_grid_mtx_.unlock();

    // mutex for the goal variable
    goal_mtx_.lock();
    ::std::vector<double> goal = goal_curr_;
    goal_mtx_.unlock();

    // to be uncommented only when doing the going back and forth of the
    // crazyfly test
    /* int period = int(int(state_hist_.size()) / 135); */
    /* if (period % 2 == 1 && period < 4) { */
    /*   goal[0] = state_ini_[0]; */
    /*   goal[1] = state_ini_[1]; */
    /*   goal[2] = state_ini_[2]; */
    /* } */

    /* if (period > 3){ */
    /*   goal[0] = state_ini_[0]; */
    /*   goal[1] = state_ini_[1]; */
    /*   goal[2] = 0; */
    /* } */

    /* if (period >= 1){ */
    /*   goal[0] = goal_curr_[0]; */
    /*   goal[1] = goal_curr_[1]; */
    /*   goal[2] = 0; */
    /* } */

    // mutex for the reference trajectory to get the start variable
    traj_ref_mtx_.lock();
    ::std::vector<::std::vector<double>> traj_ref_curr = traj_ref_curr_;
    traj_ref_mtx_.unlock();

    // get the start from the current reference trajectory
    ::std::vector<double> start;
    if (reset_path_ && !traj_curr_.empty()) {
      for (int i = 0; i < traj_curr_.size(); i++) {
        auto pt = traj_curr_[i];
        int8_t voxel_val =
            vg_util.GetVoxelGlobal(::Eigen::Vector3d(pt[0], pt[1], pt[2]));
        if (voxel_val != ENV_BUILDER_OCC && voxel_val != ENV_BUILDER_UNK) {
          start = {pt[0], pt[1], pt[2]};
          break;
        }
      }
    } else if (!traj_ref_curr.empty()) {
      // if the MIQP/MPC planner has planned at least once; remove the last
      // points of traj_ref_curr that are not free and then take the last
      // point of the free points as the starting point; not that
      // traj_ref_curr is later used to be concatenated with the generated
      // path so it is essential to remove all the points that are occupied
      ::std::vector<::std::vector<double>> traj_tmp;
      int i = 0;
      while (vg_util.GetVoxelGlobal(
                 ::Eigen::Vector3d(traj_ref_curr[i][0], traj_ref_curr[i][1],
                                   traj_ref_curr[i][2])) != ENV_BUILDER_OCC &&
             vg_util.GetVoxelGlobal(
                 ::Eigen::Vector3d(traj_ref_curr[i][0], traj_ref_curr[i][1],
                                   traj_ref_curr[i][2])) != ENV_BUILDER_UNK &&
             i < traj_ref_points_to_keep_) {
        traj_tmp.push_back(traj_ref_curr[i]);
        i = ::std::min(int(traj_ref_curr.size()) - 1, i + 1);
        if (i == int(traj_ref_curr.size()) - 1)
          break;
      }
      traj_ref_curr = traj_tmp;
      // the first point of the reference trajectory is itself in an occupied
      // or unknown voxel: no free point to start from, so no path this
      // iteration (back() of the empty vector was undefined behaviour: a
      // garbage start, or a crash)
      if (!traj_ref_curr.empty()) {
        start = {traj_ref_curr.back()[0], traj_ref_curr.back()[1],
                 traj_ref_curr.back()[2]};
      } else {
        RCLCPP_WARN(get_logger(), "first reference point not free: no start "
                                  "for the path this iteration");
      }
    } else if (!state_ini_.empty()) {
      // if the planner has not planned the first iteration yet
      start = {state_ini_[0], state_ini_[1], state_ini_[2]};
    }

    // find intermediate goal
    ::std::vector<double> goal_inter = GetIntermediateGoal(goal, vg_util);

    // clear boundary voxels
    ClearBoundary(vg_util);

    // plan a path
    ::std::vector<::std::vector<double>> path_out;
    bool valid_path;
    // plan using original method
    // no start (see above, or none of the cases applied): no path
    valid_path = !start.empty() && GetPath(start, goal_inter, vg_util, path_out);
    // plan using new method
    /* valid_path = GetPathNew(start, goal_inter, vg_util, path_out); */

    if (!valid_path) {
      RCLCPP_ERROR(get_logger(), "Couldn't find valid path using JPS/DMP");
    } else {
      // build the initial path from the start of the reference trajectory to
      // the last point of the reference trajectory if we are not resetting
      // the path (not included in the final path because it is the first
      // point of path_out)
      ::std::vector<::std::vector<double>> path_ini;
      if (traj_ref_curr.size() > 0 && !reset_path_) {
        int path_ini_start_idx = 0;
        int path_ini_end_idx = 0;
        // go through the previous path to see where we should start
        for (int i = 0; i < int(path_curr_.size() - 1); i++) {
          ::std::vector<double> s_1 = path_curr_[i];
          ::std::vector<double> s_2 = path_curr_[i + 1];
          if (IsOnSegment(traj_ref_curr[0], s_1, s_2)) {
            path_ini_start_idx = i + 1;
            break;
          }
        }
        // go through the previous path to see where we should end
        for (int i = 0; i < int(path_curr_.size() - 1); i++) {
          ::std::vector<double> s_1 = path_curr_[i];
          ::std::vector<double> s_2 = path_curr_[i + 1];
          if (IsOnSegment(traj_ref_curr.back(), s_1, s_2)) {
            path_ini_end_idx = i;
            break;
          }
        }
        // build path ini (without the last ref point because it is the start
        // of the path planning algorithm)
        path_ini.push_back(
            {traj_ref_curr[0].begin(), traj_ref_curr[0].begin() + 3});
        for (int i = path_ini_start_idx; i <= path_ini_end_idx; i++) {
          path_ini.push_back(path_curr_[i]);
        }
      }

      // join the reference trajectory to the planned path and update the
      // final path used for planning
      path_mtx_.lock();
      path_curr_.clear();
      path_curr_.insert(path_curr_.begin(), path_ini.begin(), path_ini.end());
      path_curr_.insert(path_curr_.end(), path_out.begin(), path_out.end());
      // remove segments points that give acute angles in the path
      path_curr_ = RemoveZigZagSegments(path_curr_);
      path_mtx_.unlock();

      // set the path_ready_ variable to true so we can start the trajectory
      // planning/optimization
      path_ready_ = true;

      // compute the cpu computation time
      double path_comp_time_cpu_ms =
          (double)(clock() - t_start_cpu) / CLOCKS_PER_SEC * 1e3;
      if (planner_verbose_) {
        RCLCPP_INFO(get_logger(), "path planning time: %.3fms",
                    path_comp_time_cpu_ms);
      }

      // save the computation time of the planner for statistics
      comp_time_path_.push_back(path_comp_time_cpu_ms);

      // publish the generated path
      PublishPath();
    }

    /* sleep for the remaining wall time */
    // compute wall computation time
    auto t_end_wall = ::std::chrono::high_resolution_clock::now();
    double path_comp_time_wall_ms =
        ::std::chrono::duration_cast<::std::chrono::nanoseconds>(t_end_wall -
                                                                 t_start_wall)
            .count();
    // convert from nano to milliseconds
    path_comp_time_wall_ms *= 1e-6;
    // compute remaining time to sleep
    double remaining_sleep_time_ms =
        ::std::max(0.0, path_planning_period_ * 1e3 - path_comp_time_wall_ms);
    // sleep thread
    ::std::this_thread::sleep_for(
        ::std::chrono::milliseconds(int(remaining_sleep_time_ms)));
  }
}

void Agent::VehicleLocalPositionCallback(
    const px4_msgs::msg::VehicleLocalPosition::SharedPtr msg) {
  vlp_timestamp_us_ = msg->timestamp;

  // FRD → FLU
  vlp_position_[0] = msg->x;
  vlp_position_[1] = -msg->y;
  vlp_position_[2] = -msg->z;

  vlp_velocity_[0] = msg->vx;
  vlp_velocity_[1] = -msg->vy;
  vlp_velocity_[2] = -msg->vz;
}

bool Agent::GetPathNew(::std::vector<double> &start_arg,
                       ::std::vector<double> &goal_arg,
                       ::voxel_grid_util::VoxelGrid &voxel_grid,
                       ::std::vector<::std::vector<double>> &path_out) {
  // define boolean to check if path is valid
  bool valid_path = true;

  // define start and goal
  ::Eigen::Vector3d start(start_arg[0], start_arg[1], start_arg[2]);
  ::Eigen::Vector3d goal(goal_arg[0], goal_arg[1], goal_arg[2]);

  // create global planner
  ::path_finding_util::GlobalPlanner global_planner;
  ::std::vector<::Eigen::Vector3d> path_jps =
      global_planner.PlanJPS(start, goal, &voxel_grid);
  path_out = ::path_finding_util::EigenToVector(path_jps);

  // return
  return valid_path;
}

bool Agent::GetPath(::std::vector<double> &start_arg,
                    ::std::vector<double> &goal_arg,
                    ::voxel_grid_util::VoxelGrid &vg_util,
                    ::std::vector<::std::vector<double>> &path_out) {
  // set the namespace
  using namespace JPS;

  // TODO: make the voxel grid so it can also be used here without the need to
  // free unknown voxels and rebuild the potential field free unknown voxels
  /* vg_util.FreeUnknown(); */
  vg_util.SetUnknown(99);

  // define start and goal
  Vec3f start(start_arg[0], start_arg[1], start_arg[2]);
  Vec3f goal(goal_arg[0], goal_arg[1], goal_arg[2]);

  // define clock
  clock_t t_start = clock();

  // store map in map_util
  ::std::shared_ptr<VoxelMapUtil> map_util = ::std::make_shared<VoxelMapUtil>();
  map_util->setMap(vg_util.GetOrigin(), vg_util.GetDim(), vg_util.GetData(),
                   vg_util.GetVoxSize());

  if (planner_verbose_) {
    RCLCPP_INFO(get_logger(), "map_util time: %.3fs",
                (double)(clock() - t_start) / CLOCKS_PER_SEC * 1e3);
  }

  // jps planner
  t_start = clock();
  ::std::unique_ptr<JPSPlanner3D> planner_ptr(
      new JPSPlanner3D(planner_verbose_));
  planner_ptr->setMapUtil(map_util);
  planner_ptr->updateMap();
  bool valid_jps = planner_ptr->plan(start, goal, 1, true);
  if (planner_verbose_) {
    RCLCPP_INFO(get_logger(), "JPS time: %.3fms",
                (double)(clock() - t_start) / CLOCKS_PER_SEC * 1e3);
  }
  auto path_jps = planner_ptr->getRawPath();

  // dmp planner
  // set up dmp planner
  t_start = clock();
  IterativeDMPlanner3D dmp(planner_verbose_);
  dmp.setSearchRadius(Vec3f(dmp_search_rad_, dmp_search_rad_, dmp_search_rad_));
  dmp.setCweight(1);
  // A* instead of the library's default eps 0 (Dijkstra over the whole tube): the step cost is the step length (1) + the value of
  // the voxel entered (>= 0), so the Euclidean distance in voxels is an admissible, consistent heuristic and the path has the same,
  // optimal, cost (equal-cost paths may be chosen differently). Bench, 10-cm maps: same cost in 684 of 684 plans, the search's 90th
  // percentile 36 -> 7 ms; 20-cm maps: 3.4 -> 0.7 ms.
  dmp.setEps(1.0);
  dmp.setMap(map_util, start);

  // run dmp planner
  bool valid_dist = dmp.iterativeComputePath(start, goal, path_jps, dmp_n_it_);
  if (planner_verbose_) {
    RCLCPP_INFO(get_logger(), "DMP time: %.3fms",
                (double)(clock() - t_start) / CLOCKS_PER_SEC * 1e3);
  }

  // save dmp planner output
  auto path_dmp = dmp.getRawPath();

  ::std::vector<::std::vector<double>> path_dmp_final;
  // add the start_arg because jps and dmp plan from the centers of the voxels
  // and not from the actual starting point; path shortening takes care of the
  // weird initial segment
  path_dmp_final.push_back(start_arg);
  for (auto pt : path_dmp) {
    ::std::vector<double> path_pt = {pt[0], pt[1], pt[2]};
    path_dmp_final.push_back(path_pt);
  }

  // also add the final goal point because jps and dmp plan to the centers of
  // voxels and not the actual goal; path shortening takes care of the weird
  // final segment
  path_dmp_final.push_back(goal_arg);

  // first check if the path isn't empty or the planning didn't fail
  if (!(valid_jps && valid_dist && path_dmp_final.size() >= 1)) {
    ::std::cout << "valid_jps: " << int(valid_jps)
                << " valid_dmp: " << int(valid_dist)
                << " path dmp size: " << path_dmp_final.size() << ::std::endl;
    return false;
  }

  // shorten the path
  ::std::vector<::std::vector<double>> path_out_final =
      ::path_finding_util::ShortenDMPPath(path_dmp_final, vg_util);
  path_out = path_out_final;

  /* RCLCPP_INFO(get_logger(), "finished planning"); */
  return true;
}

void Agent::CheckReferenceTrajIncrement() {
  // check if the progress is positive and the distance to the trajectory is
  // smaller than a given threshold to increment the reference trajectory
  increment_traj_ref_ = false;
  ::std::vector<double> proj_point;
  double proj_dist;
  double path_progress = ::path_finding_util::GetPathProgress(
      traj_curr_[1], traj_ref_curr_, proj_point, proj_dist);
  /* ::std::cout << "proj point: " << proj_point[0] << " " << proj_point[1] << "
   * " */
  /*             << proj_point[2] << ::std::endl; */
  /* ::std::cout << "proj dist: " << proj_dist << ::std::endl; */
  /* ::std::cout << "path progress: " << path_progress << ::std::endl; */
  if (path_progress > 0 && proj_dist < thresh_dist_) {
    starting_point_ = proj_point;
    increment_traj_ref_ = true;
  }

  /* check if we need to reset path generation in case proj_dist is bigger than
   a certain threshold or the first point of the trajectory is blocked from
   the first point of the reference trajectory */
  // first get voxel grid
  voxel_grid_mtx_.lock();
  ::voxel_grid_util::VoxelGrid vg = voxel_grid_;
  voxel_grid_mtx_.unlock();

  // transform point to voxel coordinates
  ::Eigen::Vector3d traj_1(traj_curr_[1][0], traj_curr_[1][1],
                           traj_curr_[1][2]);
  ::Eigen::Vector3d traj_ref_1(traj_ref_curr_[1][0], traj_ref_curr_[1][1],
                               traj_ref_curr_[1][2]);
  ::Eigen::Vector3d traj_1_local = vg.GetCoordLocal(traj_1);
  ::Eigen::Vector3d traj_ref_1_local = vg.GetCoordLocal(traj_ref_1);
  if (!::path_finding_util::IsLineClear(traj_1_local, traj_ref_1_local, vg, 10,
                                        false)) {
    reset_path_ = true;
  } else {
    reset_path_ = false;
  }
}

void Agent::CreateTrajectorySubsriberVector() {
  // resize the vector to the number of robots
  traj_other_sub_vec_.resize(n_rob_);

  // assign the callback function to each element of the vector with an argument
  // (which is the id of the other agent)
  for (int i = 0; i < n_rob_; i++) {
    if (i != id_ && !ignored_agent_[i]) {
      ::std::string topic_name_i = topic_name_ + "_" + ::std::to_string(i);
      // a relloc agent's trajectory as swarm_tf_node puts it into this frame (its own traj_full is in its frame)
      traj_other_sub_vec_[i] =
          create_subscription<::multi_agent_planner_msgs::msg::Trajectory>(
              topic_name_i + (relloc_agent_[i] ? "/traj_relloc" : "/traj_full"), 10,
              [this,
               i](const ::multi_agent_planner_msgs::msg::Trajectory::SharedPtr
                      msg) { this->TrajectoryOtherAgentsCallback(msg, i); });
    }
  }
}

void Agent::TrackedCallback(const ::std_msgs::msg::String::SharedPtr &msg) {
  ::std::vector<bool> set(n_rob_, false);
  ::std::istringstream in(msg->data);
  ::std::string frame;
  ::std::vector<int> rejoin;
  while (in >> frame) {
    // "<frame>!": swarm_tf_node saw relloc's transform for that drone jump: it joins again (UpdatePairModes)
    const bool jumped = !frame.empty() && frame.back() == '!';
    if (jumped) frame.pop_back();
    for (int k = 0; k < int(agent_frames_.size()) && k < n_rob_; k++) {
      if (agent_frames_[k] == frame) {
        set[k] = true;
        if (jumped) rejoin.push_back(k);
      }
    }
  }
  tracked_mtx_.lock();
  if (int(rejoin_pending_.size()) != n_rob_) rejoin_pending_.assign(n_rob_, false);
  for (int k : rejoin) rejoin_pending_[k] = true;
  tracked_set_ = set;
  tracked_time_ = now().seconds();
  tracked_mtx_.unlock();
}

void Agent::UpdateTrackedPeers() {
  tracked_mtx_.lock();
  const bool fresh = now().seconds() - tracked_time_ <= tracked_timeout_s_;
  for (int i = 0; i < n_rob_; i++) {
    tracked_now_[i] = !ignored_agent_[i] && (!relloc_agent_[i] || (fresh && tracked_set_[i]));
  }
  tracked_mtx_.unlock();
}

void Agent::TrajectoryOtherAgentsCallback(
    const ::multi_agent_planner_msgs::msg::Trajectory::SharedPtr &msg,
    const int &id) {
  double random_value = 100 * dis_(*gen_);
  if (random_value > packet_loss_percentage_) {
    // lock mutex and save the trajectory message
    traj_other_mtx_[id].lock();
    traj_other_agents_queue_[id] = *msg;
    traj_other_mtx_[id].unlock();

    // compute the communication time
    auto stamp_other = traj_other_agents_queue_[id].stamp;
    int64_t stamp_ns = stamp_other.sec * 1e9 + stamp_other.nanosec;
    int64_t stamp_now = now().nanoseconds();
    int64_t stamp_diff = stamp_now - stamp_ns;
    com_latency_ms_[id].push_back(stamp_diff / 1e6);
  }
}

void Agent::RequestSafetyPlanes() {
  // Wait for the service to be available.
  while (!planes_client_->wait_for_service(std::chrono::seconds(1))) {
    if (!rclcpp::ok()) {
      RCLCPP_ERROR(this->get_logger(),
                   "Interrupted while waiting for the service. Exiting.");
      // You might want to throw an exception or shut down here
      return;
    }
    RCLCPP_INFO(this->get_logger(),
                "Service '/get_planes' not available, waiting again...");
  }

  // Create the request (it's empty for this service)
  auto request = std::make_shared<swarmnxt_msgs::srv::GetPlanes::Request>();

  // Send the request asynchronously, but save the "future" (a handle to the
  // eventual result)
  auto result_future = planes_client_->async_send_request(request);

  // --- THIS IS THE BLOCKING PART ---
  // We spin the node *just long enough* for the future to be complete.
  // This processes the service response while blocking this function.
  RCLCPP_INFO(this->get_logger(), "Waiting for safety planes response...");
  if (rclcpp::spin_until_future_complete(
          this->get_node_base_interface(), result_future,
          std::chrono::seconds(10)) == rclcpp::FutureReturnCode::SUCCESS) {
    try {
      // Get the response from the future
      auto response = result_future.get();
      this->safety_planes_ = response->planes;
      RCLCPP_INFO(this->get_logger(),
                  "Successfully received %zu safety planes.",
                  this->safety_planes_.size());
    } catch (const std::exception &e) {
      RCLCPP_ERROR(this->get_logger(),
                   "Service call to /get_planes failed after spin: %s",
                   e.what());
    }
  } else {
    RCLCPP_ERROR(
        this->get_logger(),
        "Failed to call service /get_planes (e.g., timeout or interrupted).");
  }
}

void Agent::PublishTrajectoryFull() {
  // create trajectory message
  ::multi_agent_planner_msgs::msg::Trajectory traj_msg;

  // set the time stamp
  traj_msg.stamp = now();

  // set the planning start time
  traj_msg.planning_start_time = planning_start_time_hist_.back();

  // set the yaw angle
  traj_msg.yaw = yaw_;

  // create the trajectory message
  for (int i = 0; i <= n_hor_; i++) {
    ::multi_agent_planner_msgs::msg::State state;
    state.position = {traj_curr_[i][0], traj_curr_[i][1], traj_curr_[i][2]};
    state.velocity = {traj_curr_[i][3], traj_curr_[i][4], traj_curr_[i][5]};
    if (n_x_ > 6) {
      state.acceleration = {traj_curr_[i][6], traj_curr_[i][7],
                            traj_curr_[i][8]};
    } else {
      if (i < n_hor_) {
        state.acceleration = {control_curr_[i][0], control_curr_[i][1],
                              control_curr_[i][2]};
      }
    }
    traj_msg.states.push_back(state);
  }

  // set the time step
  traj_msg.dt = dt_;

  // the join episodes and the plan checks of this step (UpdatePairModes)
  for (int j = 0; j < int(pair_mode_.size()); j++) {
    if (j == id_) continue;
    if (pair_mode_[j] == 1) traj_msg.episode_ids.push_back(j);
    if (j < int(pair_clear_.size()) && pair_clear_[j]) traj_msg.clear_ids.push_back(j);
  }

  // publish the trajectory message
  traj_full_pub_->publish(traj_msg);
}

void Agent::PublishTrajectory() {
  if (traj_curr_.size() > 0) {
    // create path message
    ::nav_msgs::msg::Path traj_msg;

    // set the time stamp and the frame
    traj_msg.header.stamp = now();
    traj_msg.header.frame_id = world_frame_;

    // build the trajectory message
    for (int i = 0; i <= n_hor_; i++) {
      ::geometry_msgs::msg::PoseStamped pose_stamped;
      pose_stamped.header.frame_id = world_frame_;
      pose_stamped.pose.position.x = traj_curr_[i][0];
      pose_stamped.pose.position.y = traj_curr_[i][1];
      pose_stamped.pose.position.z = traj_curr_[i][2];
      traj_msg.poses.push_back(pose_stamped);
    }

    // publish the trajectory message
    traj_pub_->publish(traj_msg);
  }
}

void Agent::PublishPath() {
  // create path message
  ::nav_msgs::msg::Path path_msg;

  // get path_curr_ for publishing
  path_mtx_.lock();
  ::std::vector<::std::vector<double>> path_curr = path_curr_;
  path_mtx_.unlock();

  // set the time stamp and the frame`
  path_msg.header.stamp = now();
  path_msg.header.frame_id = world_frame_;

  // build the trajectory message
  for (int i = 0; i < int(path_curr.size()); i++) {
    ::geometry_msgs::msg::PoseStamped pose_stamped;
    pose_stamped.header.frame_id = world_frame_;
    pose_stamped.pose.position.x = path_curr[i][0];
    pose_stamped.pose.position.y = path_curr[i][1];
    pose_stamped.pose.position.z = path_curr[i][2];
    path_msg.poses.push_back(pose_stamped);
  }

  // publish the trajectory message
  path_pub_->publish(path_msg);
}

void Agent::PublishTrajectoryHistory() {
  // create path message
  ::nav_msgs::msg::Path path_msg;

  // set the time stamp and the frame
  path_msg.header.stamp = now();
  path_msg.header.frame_id = world_frame_;

  // build the trajectory message
  for (int i = 0; i < int(state_hist_.size() - 1); i++) {
    ::geometry_msgs::msg::PoseStamped pose_stamped;
    pose_stamped.header.frame_id = world_frame_;
    pose_stamped.pose.position.x = state_hist_[i][0];
    pose_stamped.pose.position.y = state_hist_[i][1];
    pose_stamped.pose.position.z = state_hist_[i][2];
    path_msg.poses.push_back(pose_stamped);
  }

  // publish the trajectory message
  traj_hist_pub_->publish(path_msg);
}

void Agent::PublishReferencePath() {
  // create reference trajectory message
  ::nav_msgs::msg::Path traj_ref_msg;

  // get path_curr_ for publishing
  traj_ref_mtx_.lock();
  ::std::vector<::std::vector<double>> traj_ref_curr = traj_ref_curr_;
  traj_ref_mtx_.unlock();

  // set the time stamp and the frame
  traj_ref_msg.header.stamp = now();
  traj_ref_msg.header.frame_id = world_frame_;

  // build the trajectory message
  for (int i = 0; i < int(traj_ref_curr.size()); i++) {
    ::geometry_msgs::msg::PoseStamped pose_stamped;
    pose_stamped.header.frame_id = world_frame_;

    pose_stamped.pose.position.x = traj_ref_curr[i][0];
    pose_stamped.pose.position.y = traj_ref_curr[i][1];
    pose_stamped.pose.position.z = traj_ref_curr[i][2];
    traj_ref_msg.poses.push_back(pose_stamped);
  }

  // publish the trajectory message
  traj_ref_pub_->publish(traj_ref_msg);
}

void Agent::PublishCurrentPosition() {
  ::std::vector<double> state_curr;
  // if we started the trajectory generation, use it for state_curr
  if (traj_curr_.size() > 0) {
    state_curr = traj_curr_[0];
  } else {
    state_curr = state_curr_;
  }

  ::std::string tf_name = "agent_" + ::std::to_string(id_);
  // create transform
  geometry_msgs::msg::TransformStamped transform;
  transform.header.stamp = now();
  transform.header.frame_id = world_frame_;
  transform.child_frame_id = tf_name;

  // Set the translation (position) of the transform
  transform.transform.translation.x = state_curr[0];
  transform.transform.translation.y = state_curr[1];
  transform.transform.translation.z = state_curr[2];

  // compute attitude
  ::Eigen::Quaterniond quat = ComputeAttitude();

  // Set the rotation (orientation) of the transform
  transform.transform.rotation.x = quat.x();
  transform.transform.rotation.y = quat.y();
  transform.transform.rotation.z = quat.z();
  transform.transform.rotation.w = quat.w();

  // Publish the transform
  tf_broadcaster_->sendTransform(transform);

  // create marker
  ::visualization_msgs::msg::Marker marker_msg;
  marker_msg.header.frame_id = world_frame_;
  marker_msg.header.stamp = now();
  marker_msg.type = visualization_msgs::msg::Marker::SPHERE;
  marker_msg.action = visualization_msgs::msg::Marker::ADD;
  marker_msg.pose.position.x = state_curr[0];
  marker_msg.pose.position.y = state_curr[1];
  marker_msg.pose.position.z = state_curr[2];
  marker_msg.pose.orientation.w = 1.0;
  marker_msg.scale.x = 2 * drone_radius_;
  marker_msg.scale.y = 2 * drone_radius_;
  marker_msg.scale.z = 2 * drone_z_offset_;
  marker_msg.color.a = 1;
  marker_msg.color.r = 0.0;
  marker_msg.color.g = 1.0;
  marker_msg.color.b = 0.0;

  // publish marker
  pos_pub_->publish(marker_msg);
}

void Agent::PublishPolyhedraSeeds() {
  // define pointcloud that contains seeds
  ::pcl::PointCloud<::pcl::PointXYZ> seed_cloud;

  // add seed points to pointcloud
  for (int i = 0; i < int(poly_seeds_.size()); i++) {
    ::pcl::PointXYZ pt;
    pt.x = poly_seeds_[i][0];
    pt.y = poly_seeds_[i][1];
    pt.z = poly_seeds_[i][2];
    seed_cloud.push_back(pt);
  }

  // create pointcloud message and publish it
  auto seed_cloud_msg = ::std::make_shared<::sensor_msgs::msg::PointCloud2>();
  ::pcl::toROSMsg(seed_cloud, *seed_cloud_msg);
  seed_cloud_msg->header.frame_id = world_frame_;
  seeds_pub_->publish(*seed_cloud_msg);
}

void Agent::PublishPolyhedra() {
  visualization_msgs::msg::MarkerArray marker_array;

  // First marker: DELETE_ALL to clear previous markers
  visualization_msgs::msg::Marker delete_marker;
  delete_marker.header.frame_id = world_frame_;
  delete_marker.header.stamp = now();
  delete_marker.ns = "polyhedra";
  delete_marker.action = visualization_msgs::msg::Marker::DELETEALL;
  marker_array.markers.push_back(delete_marker);

  int marker_id = 0;

  for (size_t poly_idx = 0; poly_idx < poly_vec_.size(); poly_idx++) {
    const auto &poly = poly_vec_[poly_idx];
    auto vertices = cal_vertices(poly);

    if (vertices.empty())
      continue;

    // Mesh marker (TRIANGLE_LIST) for faces
    visualization_msgs::msg::Marker mesh_marker;
    mesh_marker.header.frame_id = world_frame_;
    mesh_marker.header.stamp = now();
    mesh_marker.ns = "polyhedra";
    mesh_marker.id = marker_id++;
    mesh_marker.type = visualization_msgs::msg::Marker::TRIANGLE_LIST;
    mesh_marker.action = visualization_msgs::msg::Marker::ADD;
    mesh_marker.pose.orientation.w = 1.0;
    mesh_marker.scale.x = 1.0;
    mesh_marker.scale.y = 1.0;
    mesh_marker.scale.z = 1.0;
    mesh_marker.color.r = 0.0f;
    mesh_marker.color.g = 1.0f; // Match your MeshColor: 0, 170, 255
    mesh_marker.color.b = 0.0f;
    mesh_marker.color.a = 0.1f; // Semi-transparent

    // Wireframe marker (LINE_LIST) for edges
    visualization_msgs::msg::Marker edge_marker;
    edge_marker.header.frame_id = world_frame_;
    edge_marker.header.stamp = now();
    edge_marker.ns = "polyhedra";
    edge_marker.id = marker_id++;
    edge_marker.type = visualization_msgs::msg::Marker::LINE_LIST;
    edge_marker.action = visualization_msgs::msg::Marker::ADD;
    edge_marker.pose.orientation.w = 1.0;
    edge_marker.scale.x = 0.015; // Line width
    edge_marker.color.r = 0.0f;  // Match your BoundColor: 255, 0, 0
    edge_marker.color.g = 1.0f;
    edge_marker.color.b = 0.0f;
    edge_marker.color.a = 0.8f;

    // For each face, triangulate using fan method
    for (const auto &face_vertices : vertices) {
      if (face_vertices.size() < 3)
        continue;

      // Fan triangulation from first vertex
      for (size_t i = 1; i + 1 < face_vertices.size(); i++) {
        geometry_msgs::msg::Point p0, p1, p2;
        p0.x = face_vertices[0](0);
        p0.y = face_vertices[0](1);
        p0.z = face_vertices[0](2);
        p1.x = face_vertices[i](0);
        p1.y = face_vertices[i](1);
        p1.z = face_vertices[i](2);
        p2.x = face_vertices[i + 1](0);
        p2.y = face_vertices[i + 1](1);
        p2.z = face_vertices[i + 1](2);

        mesh_marker.points.push_back(p0);
        mesh_marker.points.push_back(p1);
        mesh_marker.points.push_back(p2);
      }

      // Add edges for wireframe
      for (size_t i = 0; i < face_vertices.size(); i++) {
        geometry_msgs::msg::Point p1, p2;
        p1.x = face_vertices[i](0);
        p1.y = face_vertices[i](1);
        p1.z = face_vertices[i](2);
        p2.x = face_vertices[(i + 1) % face_vertices.size()](0);
        p2.y = face_vertices[(i + 1) % face_vertices.size()](1);
        p2.z = face_vertices[(i + 1) % face_vertices.size()](2);

        edge_marker.points.push_back(p1);
        edge_marker.points.push_back(p2);
      }
    }

    if (!mesh_marker.points.empty()) {
      marker_array.markers.push_back(mesh_marker);
    }
    if (!edge_marker.points.empty()) {
      marker_array.markers.push_back(edge_marker);
    }
  }

  poly_pub_->publish(marker_array);
}

void Agent::SolveOptimizationProblem() {
  // start clock
  clock_t t_start = clock();

  // get the reference trajectory (no need for a mutex here but we add it for
  // future proofing)
  traj_ref_mtx_.lock();
  ::std::vector<::std::vector<double>> traj_ref_curr = traj_ref_curr_;
  traj_ref_mtx_.unlock();

  // define the objective function to take into account the reference trajectory
  // which is of size N and does not include the first point of the trajectory
  GRBQuadExpr obj_i(obj_grb_);
  for (int i = 1; i <= n_hor_; i++) {
    if (i == n_hor_) {
      for (int j = 0; j < 6; j++) {
        obj_i += r_n_[j] * (x_grb_[i][j] - traj_ref_curr[i - 1][j]) *
                 (x_grb_[i][j] - traj_ref_curr[i - 1][j]);
      }
    } else {
      for (int j = 0; j < 6; j++) {
        obj_i += r_x_[j] * (x_grb_[i][j] - traj_ref_curr[i - 1][j]) *
                 (x_grb_[i][j] - traj_ref_curr[i - 1][j]);
      }
    }
  }

  // the slack of the inter-agent rows (join episodes, capped slack of relloc pairs): linear, heavy
  for (auto &v : ep_slack_grb_) obj_i += join_slack_weight_ * v;
  for (auto &v : cap_slack_grb_) obj_i += join_slack_weight_ * v;

  // add interpolation variable to push first state towards actual state
  obj_i += -r_alpha_pos_ * alpha_pos_grb_;
  obj_i += -r_alpha_vel_ * alpha_vel_grb_;

  // Remove previous start constraints
  for (auto &c : start_constr_grb_) {
    model_.remove(c);
  }
  start_constr_grb_.clear();

  // Compute state_actual_predicted_
  if (use_state_estimate_ && vlp_timestamp_us_ > 0) {
    double t_measurement = static_cast<double>(vlp_timestamp_us_) * 1e-6;
    double t_now = this->now().seconds();
    double msg_age = t_now - t_measurement;
    double dt_predict = dt_ * step_plan_ + msg_age;

    // Compute predicted actual state from VLP
    std::vector<double> vlp_predicted(n_x_, 0.0);
    for (int i = 0; i < 3; i++) {
      vlp_predicted[i] = vlp_position_[i] + vlp_velocity_[i] * dt_predict;
    }
    for (int i = 0; i < 3; i++) {
      vlp_predicted[i + 3] = vlp_velocity_[i];
    }
    for (int i = 6; i < n_x_; i++) {
      vlp_predicted[i] = state_curr_[i];
    }

    // Compute position error
    double error_sq = 0.0;
    for (int i = 0; i < 3; i++) {
      double e = vlp_predicted[i] - state_curr_[i];
      error_sq += e * e;
    }
    double error_norm = std::sqrt(error_sq);

    if (error_norm > error_threshold_) {
      // Large error → use actual state to pull trajectory back
      state_actual_predicted_ = vlp_predicted;
    } else {
      // Tracking well → delta stays zero, optimizer uses predicted state
      state_actual_predicted_ = state_curr_;
    }
  } else {
    state_actual_predicted_ = state_curr_;
    if (sim_noise_std_ > 0.0) {
      std::normal_distribution<double> dist(0.0, sim_noise_std_);
      for (int i = 0; i < 6; i++) {
        state_actual_predicted_[i] += dist(rng_);
      }
    }
  }

  // Constrain start position via alpha interpolation
  for (int i = 0; i < 3; i++) {
    x_grb_[0][i].set(GRB_DoubleAttr_LB, x_lb_[i]);
    x_grb_[0][i].set(GRB_DoubleAttr_UB, x_ub_[i]);

    double delta = state_actual_predicted_[i] - state_curr_[i];
    start_constr_grb_.push_back(model_.addConstr(
        x_grb_[0][i] - delta * alpha_pos_grb_ == state_curr_[i],
        "start_pos_" + std::to_string(i)));
  }

  // Constrain start velocity via alpha interpolation
  for (int i = 3; i < 6; i++) {
    x_grb_[0][i].set(GRB_DoubleAttr_LB, -GRB_INFINITY);
    x_grb_[0][i].set(GRB_DoubleAttr_UB, GRB_INFINITY);

    double delta_vel = state_actual_predicted_[i] - state_curr_[i];

    start_constr_grb_.push_back(model_.addConstr(
        x_grb_[0][i] - delta_vel * alpha_vel_grb_ == state_curr_[i],
        "start_vel_" + std::to_string(i)));
  }

  // Fix acceleration to planned values
  for (int i = 6; i < n_x_; i++) {
    x_grb_[0][i].set(GRB_DoubleAttr_LB, state_curr_[i]);
    x_grb_[0][i].set(GRB_DoubleAttr_UB, state_curr_[i]);
  }

  // the inter-agent rows (PairRowsLinear): replaced every solve
  for (auto &c : pair_constr_grb_) {
    model_.remove(c);
  }
  pair_constr_grb_.clear();
  for (const auto &r : pair_rows_) {
    for (int k : {r.k0, r.k1}) {
      if (k > n_hor_) continue;
      GRBLinExpr e = r.n[0] * x_grb_[k][0] + r.n[1] * x_grb_[k][1] + r.n[2] * x_grb_[k][2];
      if (r.slack == 1 && !ep_slack_grb_.empty()) e -= ep_slack_grb_[k];
      if (r.slack == 2 && !cap_slack_grb_.empty()) e -= cap_slack_grb_[k];
      pair_constr_grb_.push_back(model_.addConstr(e <= r.rhs));
      if (r.k0 == r.k1) break;
    }
  }

  // remove previous polyhedra constraints
  if (at_least_1_poly_constr_grb_.size() > 0) {
    for (int i = 0; i < int(at_least_1_poly_constr_grb_.size()); i++) {
      model_.remove(at_least_1_poly_constr_grb_[i]);
    }
    for (int i = 0; i < int(poly_constr_grb_.size()); i++) {
      model_.remove(poly_constr_grb_[i]);
    }
    at_least_1_poly_constr_grb_.clear();
    poly_constr_grb_.clear();
  }

  // set the new polyhedra constraints
  ::std::vector<LinearConstraint3D> polyhedra;
  GRBLinExpr sum_bin;
  ::std::vector<GRBLinExpr> const_i;
  ::std::vector<GRBLinExpr> const_i_1;

  for (int i = 0; i < n_hor_; i++) {
    polyhedra = poly_const_final_vec_[i];
    sum_bin = 0;

    for (int j = 0; j < ::std::min(poly_hor_, int(polyhedra.size())); j++) {
      sum_bin = sum_bin + b_grb_[i][j];

      GRBLinExpr x_expr[n_x_];
      for (int j = 0; j < n_x_; j++) {
        x_expr[j] = GRBLinExpr(x_grb_[i][j]);
      }
      const_i = GetGurobiPolyhedronConstraints(polyhedra.at(j), x_expr);

      for (int j = 0; j < n_x_; j++) {
        x_expr[j] = GRBLinExpr(x_grb_[i + 1][j]);
      }
      const_i_1 = GetGurobiPolyhedronConstraints(polyhedra.at(j), x_expr);

      for (int l = 0; l < int(const_i.size()); l++) {
        poly_constr_grb_.push_back(model_.addGenConstrIndicator(
            b_grb_[i][j], 1, const_i[l], GRB_LESS_EQUAL, 0,
            "poly_const" + ::std::to_string(i) + ::std::to_string(j) +
                ::std::to_string(l)));
        poly_constr_grb_.push_back(model_.addGenConstrIndicator(
            b_grb_[i][j], 1, const_i_1[l], GRB_LESS_EQUAL, 0,
            "poly_const_1" + ::std::to_string(i) + ::std::to_string(j) +
                ::std::to_string(l)));
      }
    }

    at_least_1_poly_constr_grb_.push_back(model_.addConstr(
        sum_bin == 1, "at_least_1_poly_" + ::std::to_string(i)));
  }

  // add the objective function to the model
  model_.setObjective(obj_i, GRB_MINIMIZE);

  // set number of threads to 1 because it results in lower computation time
  // from experiments
  model_.set("Threads", ::std::to_string(1));

  // set the maximum solving time in order to avoid going over the time
  // step/period of the planning
  model_.set(GRB_DoubleParam_TimeLimit, 0.08);

  // optimize model
  optimization_failed_ = false;
  ::std::vector<::std::vector<double>> traj_curr = traj_curr_;
  ::std::vector<::std::vector<double>> control_curr = control_curr_;
  try {
    model_.optimize();
    if (::std::getenv("PLANNER_DIAG")) {   // diagnostics: the solver's status, runtime and slack of this solve
      const int st = model_.get(GRB_IntAttr_Status), solc = model_.get(GRB_IntAttr_SolCount);
      double slack = 0;
      if (solc > 0) {
        for (auto &v : ep_slack_grb_) slack += v.get(GRB_DoubleAttr_X);
        for (auto &v : cap_slack_grb_) slack += v.get(GRB_DoubleAttr_X);
      }
      int n_ep = 0;
      for (int m : pair_mode_) n_ep += m == 1;
      ::std::cout << "DIAG id " << id_ << " stamp " << now().nanoseconds() / 1000000 << " status " << st << " solcount " << solc
                  << " runtime_ms " << model_.get(GRB_DoubleAttr_Runtime) * 1e3 << " rows " << pair_rows_.size()
                  << " episodes " << n_ep << " slack " << slack;
      for (int j = 0; j < n_rob_; j++) {
        const auto &t = traj_other_agents_[j];
        if (j == id_ || t.states.size() < 2) continue;
        const double dx = t.states[1].position[0] - state_curr_[0], dy = t.states[1].position[1] - state_curr_[1],
                     dz = t.states[1].position[2] - state_curr_[2];
        ::std::cout << " dist_" << j << " " << ::std::sqrt(dx * dx + dy * dy + dz * dz);
      }
      ::std::cout << ::std::endl;
    }
    /* save the result of the optimization to the member variables */
    // first clear previous results
    traj_curr_.clear();
    control_curr_.clear();
    // go through each variable and add it to the traj_curr_/control_curr_
    // also check which polyhedron it belongs to keep it for next iteration
    poly_used_idx_.clear();
    poly_used_idx_.resize(poly_hor_, false);
    for (int i = 0; i < n_hor_ + 1; i++) {
      ::std::vector<double> state;
      for (int j = 0; j < n_x_; j++) {
        state.push_back(x_grb_[i][j].get(GRB_DoubleAttr_X));
      }
      traj_curr_.push_back(state);
      // if we aren't at the last step, save the control input
      if (i < n_hor_) {
        control_curr_.push_back({u_grb_[i][0].get(GRB_DoubleAttr_X),
                                 u_grb_[i][1].get(GRB_DoubleAttr_X),
                                 u_grb_[i][2].get(GRB_DoubleAttr_X)});

        // check which polyhedron the point belongs to
        for (int j = 0; j < poly_hor_; j++) {
          if (b_grb_[i][j].get(GRB_DoubleAttr_X)) {
            poly_used_idx_[j] = true;
          }
        }
      }
    }
  } catch (GRBException e) {
    optimization_failed_ = true;
    ::std::cout << "Error code = " << e.getErrorCode() << ::std::endl;
    ::std::cout << e.getMessage() << ::std::endl;
  } catch (...) {
    optimization_failed_ = true;
    ::std::cout << "Exception during optimization" << ::std::endl;
  }

  // if optimization failed, use the last generated trajectory to update the
  // current trajectory as well as the current control; the polyhedra that are
  // used are the ones this corridor kept, which hold that trajectory
  if (optimization_failed_) {
    int64_t stamp_ms = now().nanoseconds() / 1e6;
    ::std::cout << "id: " << id_ << " stamp optimization fail : " << stamp_ms
                << ::std::endl;
    // (the list was cleared before the solution was read, and with no solution the read threw and left it empty: the next
    // corridor kept nothing; 13 Dec 2026, 50 simulated flights with a failed solve forced every 50th: the next solve failed
    // after 8.9 % of them and the trajectory flown on left the corridor by up to 1.9 m; with the polyhedra kept, none and
    // 2 um at most, the solver's tolerance)
    poly_used_idx_.assign(poly_hor_, false);
    for (int j = 0; j < ::std::min(poly_n_kept_, poly_hor_); j++) {
      poly_used_idx_[j] = true;
    }
    if (!traj_curr.empty() && !control_curr.empty()) {
      // Remove the first element
      traj_curr.erase(traj_curr.begin());
      control_curr.erase(control_curr.begin());

      // Duplicate the last element and append it
      ::std::vector<double> last_state = traj_curr.back();
      traj_curr.push_back(last_state);
      ::std::vector<double> last_control = control_curr.back();
      control_curr.push_back(last_control);

      // save the vectors
      traj_curr_ = traj_curr;
      control_curr_ = control_curr;
    } else if (!traj_curr.empty()) {
      // no control sequence yet: this is the first solve after planning was
      // started, so there is no previous solution to shift. Keep the
      // trajectory that the start of planning initialized (the current state
      // repeated over the horizon) with zero control, which holds the agent
      // in place until a solve succeeds
      traj_curr_ = traj_curr;
      control_curr_.assign(n_hor_, ::std::vector<double>(3, 0.0));
    }
  }

  // save computation time
  comp_time_opt_.push_back((double)(clock() - t_start) / CLOCKS_PER_SEC * 1e3);
}

void Agent::ComputeYawAngle() {
  // first get the direction as the difference between the current position and
  // the last reference point
  ::Eigen::Vector3d yaw_vec(traj_ref_curr_[yaw_idx_][0] - state_curr_[0],
                            traj_ref_curr_[yaw_idx_][1] - state_curr_[1],
                            traj_ref_curr_[yaw_idx_][2] - state_curr_[2]);

  // continue only if the vector is not close to the 0 vector
  if (yaw_vec.squaredNorm() > 0.1) {
    // project on the x-y plane
    ::Eigen::Vector3d z_vec(0, 0, 1);
    yaw_vec = yaw_vec - yaw_vec.dot(z_vec) * z_vec;

    // get ref angle
    double yaw_ref = ::std::atan2(yaw_vec(1), yaw_vec(0));

    // update current angle using a P controller and the yaw velocity
    double error_ang = yaw_ref - yaw_;
    if (error_ang > M_PI) {
      error_ang = error_ang - 2 * M_PI;
    } else if (error_ang < -M_PI) {
      error_ang = error_ang + 2 * M_PI;
    }
    yaw_ = yaw_ + k_p_yaw_ * error_ang * dt_;
  }
}

::Eigen::Quaterniond Agent::ComputeAttitude() {
  // get the thrust vector from the current acceleration + gravity (we can
  // include drag forces)
  ::Eigen::Vector3d acc(state_curr_[6], state_curr_[7], state_curr_[8]);
  ::Eigen::Vector3d g(0, 0, -9.81);
  ::Eigen::Vector3d thrust = mass_ * acc - mass_ * g;
  ::Eigen::Vector3d z_b = thrust.normalized();

  // compute x_b_inter, y_b and x_b from yaw
  ::Eigen::Vector3d x_b_inter(cos(yaw_), sin(yaw_), 0);
  ::Eigen::Vector3d y_b = z_b.cross(x_b_inter);
  ::Eigen::Vector3d x_b = y_b.cross(z_b);

  // compute the rotation matrix and return the quaternion
  ::Eigen::Matrix3d rotation_matrix;
  rotation_matrix << x_b, y_b, z_b;
  return ::Eigen::Quaterniond(rotation_matrix);
}

void Agent::UpdateCurrentTrajectory() {
  double comp_time = comp_time_tot_wall_.back();
  // if the computation time smaller than the period time,
  // keep currently computed traj_curr_ and update traj_prev_
  if (dt_ * step_plan_ * 1e3 - comp_time > 0 && !skip_planning_) {
    traj_prev_ = traj_curr_;
  } else {
    int start_idx = ::std::max(
        0, static_cast<int>(floor(comp_time / (dt_ * step_plan_ * 1e3))));
    traj_curr_.clear();
    for (int i = start_idx + 1; i < traj_prev_.size(); i++) {
      traj_curr_.push_back(traj_prev_[i]);
    }
    for (int i = 0; i < start_idx + 1; i++) {
      traj_curr_.push_back(traj_curr_.back());
    }
    traj_prev_ = traj_curr_;
    planning_start_time_hist_.back() += start_idx * dt_ * step_plan_;
    // the trajectory this step computed is dropped and the one before flown on: it lies in the polyhedra this step's corridor
    // kept (its first poly_n_kept_), which stay in use with those of the dropped trajectory, so the next corridor keeps both
    // (until 13 Dec 2026 only the latter: in 50 simulated flights with a step over time forced every 17th, 51 solves within 5
    // steps after one failed, none with both; with only the former, the next step grew the same polyhedra again and ran over
    // time again)
    if (!skip_planning_) {
      poly_used_idx_.resize(poly_hor_, false);
      for (int j = 0; j < ::std::min(poly_n_kept_, poly_hor_); j++) {
        poly_used_idx_[j] = true;
      }
    }
  }
}

::std::vector<GRBLinExpr>
Agent::GetGurobiPolyhedronConstraints(LinearConstraint3D &poly, GRBLinExpr *x) {
  ::std::vector<GRBLinExpr> polyhedron_gurobi_const;
  auto A = poly.A_;
  auto b = poly.b_;
  for (int i = 0; i < A.rows(); i++) {
    GRBLinExpr lin_exp = -b[i];
    for (int j = 0; j < A.cols(); j++) {
      lin_exp = lin_exp + A(i, j) * x[j];
    }
    polyhedron_gurobi_const.push_back(lin_exp);
  }
  return polyhedron_gurobi_const;
}

void Agent::GenerateTimeAwareSafeCorridor() {
  // start clock
  clock_t t_start = clock();

  // first clear and resize the previous time aware safe corridor
  poly_const_final_vec_.clear();
  poly_const_final_vec_.resize(n_hor_);
  pair_rows_.clear();
  if (join_planes_) UpdatePairModes();

  // go through every discrete point and add hyperplanes to the safe
  // corridor
  for (int i = 0; i < n_hor_; i++) {
    // get raw polyhedra that avoid static obstacles
    ::std::vector<LinearConstraint3D> poly_const_vec = poly_const_vec_;

    // get respective position of the current agent (we have n_hor_+1
    // states)
    Vec3f pos_curr;
    if (traj_curr_.size() > 0) {
      state_mtx_.lock();
      pos_curr = Vec3f(traj_curr_[i + 1][0], traj_curr_[i + 1][1],
                       traj_curr_[i + 1][2]);
      state_mtx_.unlock();
    } else {
      pos_curr = Vec3f(state_ini_[0], state_ini_[1], state_ini_[2]);
    }

    // go through each robot and add the hyperplane
    for (int j = 0; j < n_rob_; j++) {
      // get the last trajectory of the agent
      auto stamp_other = traj_other_agents_[j].stamp;
      ::multi_agent_planner_msgs::msg::Trajectory traj = traj_other_agents_[j];

      // if j == id_, the trajectory size will be 0 so no need to check
      // that condition as well
      if (traj.states.size() != 0) {
        /* if (it_diff != 1) && i == 0) { */
        /*   ::std::cout << "stamp problem: " << stamp_diff << ::std::endl; */
        /*   ::std::cout << "stamp_now: " << stamp_now << ::std::endl; */
        /*   ::std::cout << "stamp_traj: " << stamp_ms << ::std::endl; */
        /*   ::std::cout << "stamp_traj_sec: " << stamp_other.sec <<
         * ::std::endl; */
        /*   ::std::cout << "stamp_traj_nanosec: " << stamp_other.nanosec */
        /*               << ::std::endl; */
        /*   ::std::cout << "agent id: " << j << ::std::endl; */
        /*   ::std::cout << "it_diff: " << it_diff << ::std::endl; */
        /* } */
        // get the position of the other robot
        Vec3f pos_other(traj.states[i + 1].position[0],
                        traj.states[i + 1].position[1],
                        traj.states[i + 1].position[2]);

        // get the normal vector
        Vec3f plane_point, plane_normal_final;
        PairPlane(pos_curr, pos_other, &plane_point, &plane_normal_final);
        if (PairRowsLinear()) {
          // the same constraint as a row in every polyhedron (exactly one polyhedron holds each step): two linear rows on
          // x_i and x_{i+1}; a pair in a join episode has its own plane instead (UpdatePairModes)
          if (!(j < int(pair_mode_.size()) && pair_mode_[j] == 1)) {
            pair_rows_.push_back({i, i + 1, plane_normal_final(0), plane_normal_final(1), plane_normal_final(2),
                                  plane_normal_final.dot(plane_point),
                                  (pair_slack_max_ > 0 && j < int(relloc_agent_.size()) && relloc_agent_[j]) ? 2 : 0});
          }
        } else {
          Hyperplane3D hp_rob = Hyperplane3D(plane_point, plane_normal_final);
          poly_const_vec = AddHyperplane(poly_const_vec, hp_rob);
        }
      }
    }
    // add the time aware safe corridor corresponding to the discrete
    // point i to the vectory of safe corridors
    poly_const_final_vec_[i] = poly_const_vec;
  }

  // a pair in a join episode: its frozen plane on x_3..x_n (x_1, x_2 are set by the present state), with slack
  for (int j = 0; j < int(pair_mode_.size()); j++) {
    if (j == id_ || pair_mode_[j] != 1) continue;
    for (int k = 3; k <= n_hor_; k++) {
      pair_rows_.push_back({k, k, ep_plane_[j][0], ep_plane_[j][1], ep_plane_[j][2], ep_plane_[j][3], 1});
    }
  }

  // save computation time
  comp_time_tasc_.push_back((double)(clock() - t_start) / CLOCKS_PER_SEC * 1e3);
}

void Agent::PairPlane(const Vec3f &pos_curr, const Vec3f &pos_other, Vec3f *plane_point, Vec3f *plane_normal_final) const {
  // the time-aware plane between two planned positions (as built since the planner's first version)
  Vec3f plane_normal = pos_other - pos_curr;
  Vec3f plane_normal_normalized = plane_normal.normalized();
  Vec3f pos_mid = (pos_curr + pos_other) / 2;
  // the distance along the normal with the drone's ellipsoid
  double angle_x_axis = M_PI_2 - ::std::fabs(::std::acos(plane_normal_normalized(2)));
  double t_val = ::std::atan(drone_radius_ / drone_z_offset_ * ::std::tan(angle_x_axis));
  double x_val = drone_radius_ * ::std::cos(t_val);
  double y_val = drone_z_offset_ * ::std::sin(t_val);
  double safety_dist = ::std::hypot(x_val, y_val);
  // closer than twice the safety distance: through this agent's own position
  *plane_point = pos_mid - ::std::min(2 * safety_dist, plane_normal.norm()) / 2 * plane_normal_normalized;
  // the fixed tilt of the normal (the time-varying perturbation is 0)
  Vec3f up(0, 0, 1);
  Vec3f up_2(0, 1, 0);
  Vec3f right = plane_normal_normalized.cross(up) + plane_normal_normalized.cross(up_2);
  Vec3f up_final = plane_normal_normalized.cross(up_2);
  double var_tmp = 0.1;
  *plane_normal_final = var_tmp * right + (var_tmp * up_final) + plane_normal_normalized;
}

bool Agent::PairCertificate(int j) const {
  // both agents' previous plans, shifted by one step, satisfy the time-aware planes built from them: the next solve with
  // those planes has a solution (the shifted plan), and the two drones decide alike from the same two plans
  const auto &t = traj_other_agents_[j];
  auto own = [&](int k) {
    k = ::std::min(k, int(traj_curr_.size()) - 1);
    return Vec3f(traj_curr_[k][0], traj_curr_[k][1], traj_curr_[k][2]);
  };
  auto oth = [&](int k) {
    k = ::std::min(k, int(t.states.size()) - 1);
    return Vec3f(t.states[k].position[0], t.states[k].position[1], t.states[k].position[2]);
  };
  const double tol = 1e-4;
  for (int i = 0; i < n_hor_; i++) {
    Vec3f q, n, q2, n2;
    PairPlane(own(i + 1), oth(i + 1), &q, &n);
    if (n.dot(own(i + 1) - q) > tol || n.dot(own(i + 2) - q) > tol) return false;
    PairPlane(oth(i + 1), own(i + 1), &q2, &n2);
    if (n2.dot(oth(i + 1) - q2) > tol || n2.dot(oth(i + 2) - q2) > tol) return false;
  }
  return true;
}

void Agent::UpdatePairModes() {
  // join episodes (16 Dec 2026, join_planes). An agent that joins this one's avoidance (first included, included again after
  // dropping out, or marked by swarm_tf_node after a jump of relloc's transform) while the two previous plans fail
  // PairCertificate, or whose own trajectory declares an episode with this agent, gets one plane for the whole horizon
  // instead of the time-aware planes: rebuilt every step from the two drones' positions at x_2 (the last one the present
  // state sets), two drone radii between the sides, on x_3..x_n, with slack. Both agents compute it from the same two plans.
  // The episode ends when this agent's check passes and the other agent reported its own check passed; the pair then keeps
  // the time-aware planes until it joins again.
  if (int(pair_mode_.size()) != n_rob_) {
    pair_mode_.assign(n_rob_, 0);
    pair_included_.assign(n_rob_, false);
    pair_clear_.assign(n_rob_, false);
    ep_plane_.assign(n_rob_, {0.0, 0.0, 0.0, 0.0});
  }
  ::std::vector<bool> rejoin(n_rob_, false);
  tracked_mtx_.lock();
  if (int(rejoin_pending_.size()) == n_rob_) {
    rejoin = rejoin_pending_;
    rejoin_pending_.assign(n_rob_, false);
  }
  tracked_mtx_.unlock();
  const bool diag = ::std::getenv("PLANNER_DIAG") != nullptr;
  auto lists = [](const ::std::vector<int32_t> &v, int k) { return ::std::find(v.begin(), v.end(), k) != v.end(); };
  for (int j = 0; j < n_rob_; j++) {
    if (j == id_) continue;
    const auto &t = traj_other_agents_[j];
    const bool inc = t.states.size() > size_t(n_hor_) && traj_curr_.size() > size_t(n_hor_);
    if (!inc) {
      pair_mode_[j] = 0;
      pair_included_[j] = false;
      pair_clear_[j] = false;
      continue;
    }
    const bool cert = PairCertificate(j);
    pair_clear_[j] = cert;
    const bool peer_ep = lists(t.episode_ids, id_) && !lists(t.clear_ids, id_);   // the other agent is in an episode with us
    const bool peer_clear = lists(t.clear_ids, id_);
    bool enter = false;
    if (!pair_included_[j] || rejoin[j]) {
      pair_included_[j] = true;
      enter = !cert || peer_ep;
      if (!enter && pair_mode_[j] == 0 && diag)
        ::std::cout << "JOIN id " << id_ << " other " << j << " clean" << (rejoin[j] ? " (rejoin)" : "") << ::std::endl;
    } else if (pair_mode_[j] == 0) {
      enter = peer_ep;
    } else if (cert && peer_clear) {
      pair_mode_[j] = 0;
      if (diag) ::std::cout << "JOIN id " << id_ << " other " << j << " episode over" << ::std::endl;
      continue;
    }
    if (enter && pair_mode_[j] == 0 && diag)
      ::std::cout << "JOIN id " << id_ << " other " << j << " episode" << (rejoin[j] ? " (rejoin)" : "")
                  << (peer_ep ? " (declared by the other)" : "") << ::std::endl;
    if (enter) pair_mode_[j] = 1;
    if (pair_mode_[j] == 1) {
      Vec3f c(traj_curr_[3][0], traj_curr_[3][1], traj_curr_[3][2]);
      Vec3f o(t.states[3].position[0], t.states[3].position[1], t.states[3].position[2]);
      Vec3f d = o - c;
      if (d.norm() < 1e-6) {
        c = Vec3f(traj_curr_[1][0], traj_curr_[1][1], traj_curr_[1][2]);
        o = Vec3f(t.states[1].position[0], t.states[1].position[1], t.states[1].position[2]);
        d = o - c;
      }
      const Vec3f n = d.norm() > 1e-9 ? Vec3f(d / d.norm()) : Vec3f(1, 0, 0);
      const Vec3f m = (c + o) / 2;
      ep_plane_[j] = {n(0), n(1), n(2), n.dot(m) - drone_radius_};
    }
  }
}

::std::vector<LinearConstraint3D>
Agent::AddHyperplane(::std::vector<LinearConstraint3D> &poly_const_vec,
                     Hyperplane3D &hp) {
  ::std::vector<LinearConstraint3D> poly_const_tmp;
  for (auto &poly_i : poly_const_vec) {
    auto A_ = poly_i.A_;
    auto b_ = poly_i.b_;
    A_.conservativeResize(A_.rows() + 1, A_.cols());
    A_.row(A_.rows() - 1) = hp.n_;
    b_.conservativeResize(b_.size() + 1);
    b_(b_.size() - 1) =
        (hp.n_[0] * hp.p_[0] + hp.n_[1] * hp.p_[1] + hp.n_[2] * hp.p_[2]);
    poly_i.A_ = A_;
    poly_i.b_ = b_;
    poly_const_tmp.push_back(poly_i);
  }
  return poly_const_tmp;
}

void Agent::CheckOthersTrajectories() {
  skip_planning_ = false;
  double planning_start_time = planning_start_time_hist_.back();
  for (int i = 0; i < n_rob_; i++) {
    if (i != id_ && tracked_now_[i]) {
      ::multi_agent_planner_msgs::msg::Trajectory traj = traj_other_agents_[i];
      double time_diff = fabs(traj.planning_start_time - planning_start_time +
                              dt_ * step_plan_);

      /* std::cout << "id: " << id_ << " i: " << i */
      /*           << " planning time other: " << std::setprecision(15) */
      /*           << traj_other_agents_[i].planning_start_time */
      /*           << " current planning time:" << planning_start_time */
      /*           << " time_diff: " << time_diff << std::endl; */

      /* auto stamp_other = traj.stamp; */
      /* int64_t stamp_ns = stamp_other.sec * 1e9 + stamp_other.nanosec; */
      /* int64_t stamp_now = now().nanoseconds(); */
      /* int64_t stamp_diff = stamp_now - stamp_ns; */
      /* double passed_time = stamp_diff / 1e6; */
      /* bool delay_constraint = */
      /*     (passed_time < dis_(*gen_) * communication_delay_ * 1e3); */
      /* if (time_diff > 0.01 || delay_constraint) { */
      if (time_diff > 0.01) {
        skip_planning_ = true;
        break;
      }
    }
  }
}

void Agent::GenerateSafeCorridor() {
  // start clock
  clock_t t_start = clock();

  // define new polyhedra seeds for visualization
  ::std::vector<::std::vector<double>> poly_seeds_new;

  // define new contraints
  ::std::vector<LinearConstraint3D> poly_const_vec_new;

  // define vector for visualization of the polyhedra
  vec_E<Polyhedron3D> poly_vec_new;

  // if the trajectory fits inside the last polyhedron, keep that
  // polyhedron; this is to avoid some edge cases where the optimizer uses all
  // polyhedra when its not necessary and no additional polyhedra are generated
  // because the polyhedra horizon has been reached
  if (poly_const_vec_.size() > 0) {
    bool poly_used = true;
    for (int j = 0; j < traj_curr_.size(); j++) {
      Vec3f pt(traj_curr_[j][0], traj_curr_[j][1], traj_curr_[j][2]);
      if (!poly_const_vec_.back().inside(pt)) {
        poly_used = false;
        break;
      }
    }
    if (poly_used == true) {
      poly_vec_new.push_back(poly_vec_.back());
      poly_const_vec_new.push_back(poly_const_vec_.back());
      poly_seeds_new.push_back(poly_seeds_.back());
    }
  }

  // keep the polyhedra that were used in the previous optimization for the
  // trajectory generation for feasibility guarantees if this was not the first
  // optimization or the trajectory is not fully contained in the last
  // polyhedron
  if (poly_const_vec_.size() > 0 && poly_vec_new.size() == 0) {
    const int n_prev = int(poly_const_vec_.size());
    ::std::vector<char> keep(n_prev, 0);
    int n_used = 0;
    for (int i = 0; i < n_prev && i < int(poly_used_idx_.size()); i++) {
      keep[i] = poly_used_idx_[i];
      n_used += keep[i];
    }
    // the MPC also goes from one polyhedron to another through a common face, past the polyhedron that joined them with
    // overlapping space, which was then dropped and the corridor broken (12 Dec 2026, simulated cluttered rooms: 0.1 % of
    // the planning steps): when the used polyhedra share no overlapping space with each other, the fewest of the corridor's
    // other polyhedra that join them are kept too
    if (n_used > 1 && n_prev <= 16) {
      ::std::vector<unsigned> adj(n_prev, 0);
      for (int i = 0; i < n_prev; i++) {
        for (int j = i + 1; j < n_prev; j++) {
          const ::Eigen::Vector3d hint(poly_seeds_[i][0], poly_seeds_[i][1], poly_seeds_[i][2]);
          if (::poly_overlap::MaxInscribedBall({{&poly_const_vec_[i].A_, &poly_const_vec_[i].b_},
                                                {&poly_const_vec_[j].A_, &poly_const_vec_[j].b_}},
                                               hint, 1.0) > 1e-4) {
            adj[i] |= 1u << j;
            adj[j] |= 1u << i;
          }
        }
      }
      auto connected = [&](unsigned m) {
        unsigned seen = m & (~m + 1), frontier = seen;
        while (frontier) {
          unsigned next = 0;
          for (int i = 0; i < n_prev; i++) {
            if (frontier >> i & 1) {
              next |= adj[i] & m;
            }
          }
          frontier = next & ~seen;
          seen |= next;
        }
        return seen == m;
      };
      unsigned used = 0;
      for (int i = 0; i < n_prev; i++) {
        used |= unsigned(keep[i] != 0) << i;
      }
      if (!connected(used)) {
        unsigned best = used;
        int best_n = 99;
        for (unsigned m = 0; m < (1u << n_prev); m++) {
          if ((m & used) == used && __builtin_popcount(m) < best_n && connected(m)) {
            best = m;
            best_n = __builtin_popcount(m);
          }
        }
        for (int i = 0; i < n_prev; i++) {
          keep[i] = keep[i] || (best >> i & 1);
        }
      }
    }
    // insert poly and seed
    for (int i = 0; i < n_prev; i++) {
      if (keep[i]) {
        poly_vec_new.push_back(poly_vec_[i]);
        poly_const_vec_new.push_back(poly_const_vec_[i]);
        poly_seeds_new.push_back(poly_seeds_[i]);
      }
    }
  }

  // generate new polyhedra using the global path until poly_hor_
  // first copy the global path and add the current state to it
  path_mtx_.lock();
  ::std::deque<::std::vector<double>> path_curr(path_curr_.begin(),
                                                path_curr_.end());
  path_mtx_.unlock();
  path_curr.push_front({state_curr_[0], state_curr_[1], state_curr_[2]});

  // then copy the voxel grid used for the generation
  voxel_grid_mtx_.lock();
  ::voxel_grid_util::VoxelGrid vg_util = voxel_grid_;
  voxel_grid_mtx_.unlock();

  // then find segment outside the polyhedra in our poly_const_vec_new by
  // walking on the path starting from the current position
  int n_poly = poly_const_vec_new.size();
  poly_n_kept_ = n_poly;
  // generate new poly
  // start by sampling the path until we reach a point that is outside the
  // polyhedra that already exist and that is different that the seeds of
  // these polyhedra
  int path_idx = 1;
  ::Eigen::Vector3d curr_pt(path_curr[0][0], path_curr[0][1], path_curr[0][2]);
  // set the unknown voxels to occupied before generating the Safe Corridor
  vg_util.OccupyUnknown();
  // and the window's border, corridor_border_ (the map's inflation) wide: an obstacle just beyond the window is not in the
  // map, so nothing kept the corridor that far from it (13 Dec 2026, three simulated agents: one climbing at 2 m/s got a map
  // whose window ended just under the ceiling, a polyhedron reached the ceiling and the agent came within 0.24 m of it; in
  // 50 single-agent flights 5 % of the steps had a polyhedron closer than 0.2 m to an obstacle beyond its window)
  {
    ::std::vector<int8_t> &data = vg_util.GetData();
    const ::Eigen::Vector3i dm = vg_util.GetDim();
    const int w = int(::std::ceil(corridor_border_ / vg_util.GetVoxSize() - 1e-9));
    for (int z = 0; z < dm[2]; z++) {
      for (int y = 0; y < dm[1]; y++) {
        const bool edge_yz = z < w || z >= dm[2] - w || y < w || y >= dm[1] - w;
        for (int x = 0; x < dm[0]; x++) {
          if (edge_yz || x < w || x >= dm[0] - w) {
            data[size_t(x) + size_t(y) * dm[0] + size_t(z) * dm[0] * dm[1]] = ENV_BUILDER_OCC;
          }
        }
      }
    }
  }
  double voxel_size = vg_util.GetVoxSize();
  ::Eigen::Vector3d origin = vg_util.GetOrigin();
  ::Eigen::Vector3i dim = vg_util.GetDim();
  const ::std::vector<int8_t> &grid = vg_util.GetData();
  auto voxel_of = [&](const ::Eigen::Vector3d &p) {
    return Vec3i(int((p[0] - origin[0]) / voxel_size), int((p[1] - origin[1]) / voxel_size),
                 int((p[2] - origin[2]) / voxel_size));
  };
  // a voxel the corridor counts as occupied (unknown ones are, and outside the grid)
  auto occupied = [&](const Vec3i &v) {
    return v[0] < 0 || v[1] < 0 || v[2] < 0 || v[0] >= dim[0] || v[1] >= dim[1] || v[2] >= dim[2] ||
           grid[size_t(v[0]) + size_t(v[1]) * dim[0] + size_t(v[2]) * dim[0] * dim[1]] >= CVX_DCMP_OCC;
  };
  // a point inside a polyhedron within the MPC's tolerance (1 um)
  auto holds = [](const LinearConstraint3D &c, const ::Eigen::Vector3d &p) {
    return ((c.A_ * p - c.b_).array() <= 1e-6).all();
  };
  // the overlapping space of a polyhedron with the corridor so far: the radius of the largest ball it shares with one of the
  // polyhedra (none: 0.1 mm or less, touching on a face or an edge at best)
  auto overlap = [&](const LinearConstraint3D &c, const ::Eigen::Vector3d &hint) {
    double r = -::std::numeric_limits<double>::infinity();
    for (const LinearConstraint3D &p : poly_const_vec_new) {
      r = ::std::max(r, ::poly_overlap::MaxInscribedBall({{&p.A_, &p.b_}, {&c.A_, &c.b_}}, hint, 1.0));
    }
    return r;
  };
  const double kNoOverlap = 1e-4;
  // the agent's position starts the MPC's first segment, so the corridor must hold it: when no kept polyhedron does, the
  // first new polyhedron is grown from the agent's voxel (the walk would start 1 cm ahead), keeping that whole voxel (the
  // decomposition's sloped planes cut a third of the seed voxels; in 50 simulated flights the agent was once outside its
  // corridor, 12 Dec 2026)
  const ::Eigen::Vector3d p_agent = curr_pt;
  bool agent_seed = true;
  for (const LinearConstraint3D &c : poly_const_vec_new) {
    agent_seed = agent_seed && !holds(c, p_agent);
  }
  // no kept polyhedron holds the agent and they fill the corridor: the last one gives way to the agent's (planning started
  // again elsewhere, as the drone GUI's planning_stop / planning_start do, kept the polyhedra of before: every solve failed,
  // and once a failed solve keeps the polyhedra the flown trajectory lies in, the planner never recovered; 13 Dec 2026,
  // simulated)
  if (agent_seed && n_poly >= poly_hor_ && n_poly > 0) {
    poly_vec_new.pop_back();
    poly_const_vec_new.pop_back();
    poly_seeds_new.pop_back();
    n_poly--;
    poly_n_kept_ = n_poly;
  }
  // a polyhedron grown from a voxel (keep: holding that whole voxel)
  auto grow_poly = [&](const Vec3i &seed, int conv, bool keep, Polyhedron3D &poly, LinearConstraint3D &cons) {
    bool use_cvx_new = use_cvx_new_;
    // first check if the seed is constrained from a given direction
    if ((vg_util.IsOccupied(::Eigen::Vector3i(seed[0] - 1, seed[1], seed[2])) &&
         vg_util.IsOccupied(::Eigen::Vector3i(seed[0] + 1, seed[1], seed[2]))) ||
        (vg_util.IsOccupied(::Eigen::Vector3i(seed[0], seed[1] - 1, seed[2])) &&
         vg_util.IsOccupied(::Eigen::Vector3i(seed[0], seed[1] + 1, seed[2]))) ||
        (vg_util.IsOccupied(::Eigen::Vector3i(seed[0], seed[1], seed[2] - 1)) &&
         vg_util.IsOccupied(::Eigen::Vector3i(seed[0], seed[1], seed[2] + 1)))) {
      use_cvx_new = true;
    }
    // use point as seed for polyhedra
    // check if use voxel grid based method or liu's method
    poly = Polyhedron3D();
    ::std::vector<int8_t> grid_data = vg_util.GetData();
    if (use_cvx_) {
      if (use_cvx_new) {
        // if use new method
        poly = ::convex_decomp_lib::GetPolyOcta3DNew(seed, grid_data, dim, n_it_decomp_, voxel_size, conv, origin, keep);
      } else {
        // use original method
        poly = ::convex_decomp_lib::GetPolyOcta3D(seed, grid_data, dim, n_it_decomp_, voxel_size, conv, origin, keep);
      }
    } else {
      // TODO (but not essential) : use liu's method
    }

    // convert polyhedron to linear constraints; first gets Vec3f point and second gets Vec3f normals defining hyperplanes
    auto poly_inf = poly.cal_normals();
    int size_poly = poly_inf.size();
    MatDNf<3> A_poly(size_poly, 3);
    VecDf b_poly(size_poly);
    for (int i = 0; i < size_poly; i++) {
      A_poly.row(i) = poly_inf[i].second;
      b_poly(i) = poly_inf[i].first.dot(poly_inf[i].second);
    }
    cons = LinearConstraint3D(A_poly, b_poly);
  };
  // whether the path walked so far went through a voxel free for the corridor
  bool reached_free = false;
  while (n_poly < poly_hor_) {
    reached_free = reached_free || !occupied(voxel_of(curr_pt));
    ::Eigen::Vector3d next_pt(path_curr[path_idx][0], path_curr[path_idx][1],
                              path_curr[path_idx][2]);
    ::Eigen::Vector3d diff = (next_pt - curr_pt);
    double dist_next = diff.norm();
    double samp_dist = voxel_size / 10;
    if (dist_next > samp_dist) {
      // sample the next point along the line between the current point
      // and the next point
      curr_pt = curr_pt + samp_dist * diff / dist_next;
    } else {
      // set current point to the next path point
      curr_pt = next_pt;

      // increment path index and check if the next point is the last
      // point
      path_idx = path_idx + 1;
      if (path_idx == int(path_curr.size())) {
        // we reached the final point
        break;
      }
    }

    // check if point is in at least one poly
    bool inside_at_least_one_poly = false;
    for (int i = 0; i < int(poly_const_vec_new.size()); i++) {
      if (poly_const_vec_new[i].inside(
              Vec3f(curr_pt(0), curr_pt(1), curr_pt(2)))) {
        inside_at_least_one_poly = true;
        break;
      }
    }

    // if the point is in at least one poly, continue to the next sampled
    // point on the path (but first the agent's voxel when no polyhedron holds the agent)
    if (inside_at_least_one_poly && !agent_seed) {
      continue;
    }

    // set curr_pt to the previous point
    ::Eigen::Vector3d seed_pt = curr_pt;
    if (agent_seed) {
      seed_pt = p_agent;
    } else if (dist_next > 0) {
      seed_pt = curr_pt - ::std::min(samp_dist, dist_next) * diff / dist_next;
    }
    const bool grow_agent = agent_seed;
    agent_seed = false;

    // check if current point is not a previous seed
    Vec3i seed = voxel_of(seed_pt);

    // the seeds compared as voxels (centres within half a voxel): those of the kept polyhedra were computed from an earlier
    // map origin, so equal doubles missed the same voxel and a kept polyhedron was grown again, a copy taking a place in
    // the corridor
    bool is_previous_seed = false;
    for (int i = 0; i < int(poly_seeds_new.size()); i++) {
      Vec3f seed_world;
      seed_world[0] = seed[0] * voxel_size + voxel_size / 2 + origin[0];
      seed_world[1] = seed[1] * voxel_size + voxel_size / 2 + origin[1];
      seed_world[2] = seed[2] * voxel_size + voxel_size / 2 + origin[2];
      if (::std::fabs(seed_world(0) - poly_seeds_new[i][0]) < voxel_size / 2 &&
          ::std::fabs(seed_world(1) - poly_seeds_new[i][1]) < voxel_size / 2 &&
          ::std::fabs(seed_world(2) - poly_seeds_new[i][2]) < voxel_size / 2) {
        is_previous_seed = true;
        break;
      }
    }

    // if the seed was already used for one of the polyhedra, continue to
    // the next sampled point on the path; not the agent's voxel: no kept polyhedron holds the agent, so one grown from that
    // voxel left the agent out (the decomposition's sloped planes: a drone hovering on such a plane drifted 4e-6 out of its
    // only polyhedron and 33 solves in a row failed, 13 Dec 2026)
    if (is_previous_seed && !grow_agent) {
      continue;
    }

    // seeds only in free voxels: the corridor ends where the walk enters a voxel it counts as occupied (a polyhedron grown
    // from one holds it; the path search crosses unknown voxels, and the line from the agent to the path's first point is
    // not searched at all), except on the way out of such voxels from the agent's position
    if (reached_free && occupied(seed)) {
      break;
    }

    /* generate polyhedron */
    // first push seed into the new poly_seeds list
    Vec3f seed_world;
    seed_world[0] = seed[0] * voxel_size + voxel_size / 2 + origin[0];
    seed_world[1] = seed[1] * voxel_size + voxel_size / 2 + origin[1];
    seed_world[2] = seed[2] * voxel_size + voxel_size / 2 + origin[2];
    poly_seeds_new.push_back({seed_world(0), seed_world(1), seed_world(2)});
    // (the agent's own polyhedron holds its whole voxel)
    Polyhedron3D poly_new;
    LinearConstraint3D cons_new;
    grow_poly(seed, -(n_poly + 1), grow_agent, poly_new, cons_new);
    // a polyhedron that leaves out the point it was grown for is grown again keeping its whole seed voxel: the walk takes
    // that voxel as covered (a seed already) and grows the next polyhedron one voxel on, which meets the corridor on a face
    // at best or comes out the same, and the corridor holds no path beyond the agent (13 and 15 Dec 2026, simulated rooms
    // whose way through is one voxel high: the reference stopped at the agent and the agent stayed)
    if (!grow_agent && !holds(cons_new, seed_pt)) {
      grow_poly(seed, -(n_poly + 1), true, poly_new, cons_new);
    }

    // increment the number of polyhedra
    n_poly = n_poly + 1;

    // the MPC passes from one polyhedron to the next only through their intersection (every segment of its trajectory lies
    // in one polyhedron): a polyhedron without overlapping space with the corridor so far (0.1 mm or less: touching on a
    // face or an edge at best) ends the corridor before it, except for the agent's own (11-12 Dec 2026, simulated cluttered
    // rooms: 0.6 % of the new polyhedra; 15 Dec 2026, a one-voxel staircase turn: the MPC crossed into such a polyhedron
    // exactly on the edge it shared with the corridor)
    if (!grow_agent && !poly_const_vec_new.empty() && overlap(cons_new, seed_pt) <= kNoOverlap) {
      poly_seeds_new.pop_back();
      break;
    }

    poly_vec_new.push_back(poly_new);
    poly_const_vec_new.push_back(cons_new);
  }

  // save polyhedra and seeds
  poly_vec_ = poly_vec_new;
  poly_const_vec_ = poly_const_vec_new;
  poly_seeds_ = poly_seeds_new;

  // save computation time
  comp_time_sc_.push_back((double)(clock() - t_start) / CLOCKS_PER_SEC * 1e3);
}

void Agent::GenerateReferenceTrajectory() {
  // get reference path
  path_mtx_.lock();
  ::std::vector<::std::vector<double>> path_curr = path_curr_;
  path_mtx_.unlock();

  // find the starting point from the previous reference trajectory
  int traj_ref_start_idx = 0;
  ::std::vector<double> starting_point;
  ::std::vector<double> last_point;
  if (traj_ref_curr_.size() > 0 && !reset_path_) {
    traj_ref_mtx_.lock();
    if (increment_traj_ref_) {
      starting_point = {traj_ref_curr_[1][0], traj_ref_curr_[1][1],
                        traj_ref_curr_[1][2]};
      /* starting_point = starting_point_; */
    } else {
      starting_point = {traj_ref_curr_[0][0], traj_ref_curr_[0][1],
                        traj_ref_curr_[0][2]};
    }
    last_point = traj_ref_curr_.back();
    traj_ref_mtx_.unlock();
  } else {
    starting_point = path_curr[0];
    last_point = path_curr[0];
    traj_ref_start_idx = -1;
  }

  int start_idx = 0;
  /***** Option 1 - best option so far *****/
  // find the segment of the path that contains the starting point
  for (int i = 0; i < int(path_curr.size() - 1); i++) {
    ::std::vector<double> s_1 = path_curr[i];
    ::std::vector<double> s_2 = path_curr[i + 1];
    if (IsOnSegment(starting_point, s_1, s_2)) {
      start_idx = i + 1;
      break;
    }
  }
  // remove first start_idx elements from the path_curr (better to use
  // deque structure but here the vector is small), and add the starting point
  // at the beginning
  ::std::vector<::std::vector<double>> path_samp;
  path_samp.push_back(starting_point);
  for (int i = start_idx; i < int(path_curr.size()); i++) {
    path_samp.push_back(path_curr[i]);
  }

  /***** Option 2 *****/
  // find the segment of the path that contains the last point
  /* for (int i = 0; i < int(path_curr.size() - 1); i++) { */
  /*   ::std::vector<double> s_1 = path_curr[i]; */
  /*   ::std::vector<double> s_2 = path_curr[i + 1]; */
  /*   if (IsOnSegment(last_point, s_1, s_2)) { */
  /*     start_idx = i + 1; */
  /*     break; */
  /*   } */
  /* } */
  // build path from reference trajectory and start_idx
  /* ::std::vector<::std::vector<double>> path_samp; */
  /* if (traj_ref_start_idx >= 0 && traj_ref_curr_.size() > 1) { */
  /*   path_samp.insert(path_samp.begin(), */
  /*                    traj_ref_curr_.begin() + traj_ref_start_idx, */
  /*                    traj_ref_curr_.end() - 1); */
  /* } */
  /* path_samp.push_back(last_point); */
  /* for (int i = start_idx; i < int(path_curr.size()); i++) { */
  /*   path_samp.push_back(path_curr[i]); */
  /* } */

  // the reference follows the path only as far as the corridor holds it, measured along the path: its points are 0.4 m
  // apart at 4 m/s, and where the corridor reached less far along a path that turns (one-voxel passages), the straight line
  // to the first point beyond left the corridor at once, the reference was the agent's position alone and the agent stayed
  // (13 Dec 2026, simulated rooms whose way through is one voxel wide). The path is walked in 1-cm steps from the starting
  // point over the reference's length and cut at the furthest point the corridor holds: the corridor joins its polyhedra,
  // so a stretch of path outside it before that point (a sloped plane cutting a corner of the path) is passed through the
  // corridor (cut at the first point outside instead, such a stretch 3 cm from the agent kept it waiting for good: 13 Dec
  // 2026, simulated room envs_v3 d1.8_s79)
  if (!poly_const_vec_.empty() && path_samp.size() > 1) {
    auto held = [&](const ::Eigen::Vector3d &q) {
      for (const LinearConstraint3D &c : poly_const_vec_) {
        if (((c.A_ * q - c.b_).array() <= 1e-6).all()) {
          return true;
        }
      }
      return false;
    };
    const double horizon = n_hor_ * path_vel_max_ * dt_;
    int cut_seg = -1;
    ::Eigen::Vector3d cut_pt = ::Eigen::Vector3d::Zero();
    double walked = 0;
    for (int i = 0; i + 1 < int(path_samp.size()) && walked <= horizon; i++) {
      const ::Eigen::Vector3d a(path_samp[i][0], path_samp[i][1], path_samp[i][2]);
      const ::Eigen::Vector3d b(path_samp[i + 1][0], path_samp[i + 1][1], path_samp[i + 1][2]);
      const double len = (b - a).norm();
      const int n = ::std::max(1, int(::std::ceil(len / 0.01)));
      for (int k = 1; k <= n && walked <= horizon; k++) {
        const ::Eigen::Vector3d q = a + (b - a) * (double(k) / n);
        walked += len / n;
        if (held(q)) {
          cut_seg = i;
          cut_pt = q;
        }
      }
    }
    ::std::vector<::std::vector<double>> path_cut = {path_samp[0]};
    for (int i = 1; i <= cut_seg; i++) {
      path_cut.push_back(path_samp[i]);
    }
    if (cut_seg >= 0) {
      path_cut.push_back({cut_pt[0], cut_pt[1], cut_pt[2]});
    }
    path_samp = path_cut;
  }

  // sample from the path the reference trajectory
  ::std::vector<::std::vector<double>> traj_ref_curr = SamplePath(path_samp);

  // keep only the points that are in the free voxels
  // TODO: test performance with and without
  traj_ref_curr = KeepOnlyFreeReference(traj_ref_curr);

  // generate velocity reference from the reference path
  if (traj_ref_curr.size() > 1) {
    double v_x, v_y, v_z;
    for (int i = 0; i < int(traj_ref_curr.size()) - 1; i++) {
      double dist = GetDistanceSquared(traj_ref_curr[i], traj_ref_curr[i + 1]);
      dist = ::std::sqrt(dist);
      if (dist > 1e-2) {
        // along the path, towards the goal: the reference runs from the drone (index 0) to the goal, so the direction of
        // travel at point i is i -> i + 1 (it was i + 1 -> i, a velocity reference opposite to the motion, since 3f7a1ee)
        v_x =
            path_vel_ * (traj_ref_curr[i + 1][0] - traj_ref_curr[i][0]) / dist;
        v_y =
            path_vel_ * (traj_ref_curr[i + 1][1] - traj_ref_curr[i][1]) / dist;
        v_z =
            path_vel_ * (traj_ref_curr[i + 1][2] - traj_ref_curr[i][2]) / dist;
      } else {
        v_x = 0;
        v_y = 0;
        v_z = 0;
      }
      traj_ref_curr[i].insert(traj_ref_curr[i].end(), {v_x, v_y, v_z});
    }
    traj_ref_curr.back().insert(traj_ref_curr.back().end(), {v_x, v_y, v_z});
  }

  // save the reference trajectory
  traj_ref_mtx_.lock();
  traj_ref_curr_ = traj_ref_curr;
  traj_ref_mtx_.unlock();
}

::std::vector<::std::vector<double>>
Agent::RemoveZigZagSegments(::std::vector<::std::vector<double>> path) {
  // get voxel grid to check if line is clear when removing zigzags
  voxel_grid_mtx_.lock();
  ::voxel_grid_util::VoxelGrid vg_util = voxel_grid_;
  voxel_grid_mtx_.unlock();

  // remove unnecessary points that are in the middle of 2 segments forming an
  // acute angle
  for (int i = 0; i < int(path.size()) - 2; i++) {
    ::std::vector<double> sg_1 = {path[i][0] - path[i + 1][0],
                                  path[i][1] - path[i + 1][1],
                                  path[i][2] - path[i + 1][2]};
    ::std::vector<double> sg_2 = {path[i + 1][0] - path[i + 2][0],
                                  path[i + 1][1] - path[i + 2][1],
                                  path[i + 1][2] - path[i + 2][2]};
    if (DotProduct(sg_1, sg_2) < 0 ||
        (remove_corners_ && DotProduct(sg_1, sg_2) == 0)) {
      // if acute angle, check if the line is clear between the points that
      // will remain after removing the midpoint of the 2 segments; first
      // transform point to voxel coordinates
      ::Eigen::Vector3d pt_1(path[i][0], path[i][1], path[i][2]);
      ::Eigen::Vector3d pt_2(path[i + 2][0], path[i + 2][1], path[i + 2][2]);
      ::Eigen::Vector3d pt_1_local = vg_util.GetCoordLocal(pt_1);
      ::Eigen::Vector3d pt_2_local = vg_util.GetCoordLocal(pt_2);
      if (::path_finding_util::IsLineClear(pt_1_local, pt_2_local, vg_util,
                                           (pt_1_local - pt_2_local).norm(),
                                           false)) {
        path.erase(path.begin() + i + 1);
        i = ::std::max(0, i - 2);
      }
    }
  }
  return path;
}

::std::vector<std::vector<double>>
Agent::SamplePath(::std::vector<::std::vector<double>> &path) {
  // create empty reference traj and add the first point to it
  ::std::vector<::std::vector<double>> traj_ref;

  // check if path has less than 2 points
  if (path.size() < 2) {
    // check if it has one element
    if (path.size() == 1) {
      // return the point as a reference and set velocity reference to 0
      for (int i = 0; i < n_hor_; i++) {
        traj_ref.push_back(path[0]);
      }
    } else {
      RCLCPP_ERROR(get_logger(),
                   "the reference path used for sampling is empty");
    }
    return traj_ref;
  }

  // compute path sampling velocity using the path and the potential field
  path_vel_ = ComputePathVelocity(path);
  /* RCLCPP_INFO(get_logger(), "path_vel: %f", path_vel_); */

  // compute sampling distance from path velocity and time step
  double samp_dist = path_vel_ * dt_;

  // path_idx indicates the index of the path point we are considering
  int path_idx = 1;

  // ref_idx indicates the number of ref points sampled so far
  int ref_idx = 0;

  ::Eigen::Vector3d curr_pt(path[0][0], path[0][1], path[0][2]);
  traj_ref.push_back(path.front());
  double limit_dist = samp_dist;
  while (ref_idx < n_hor_) {
    // compute distance to the next point
    ::Eigen::Vector3d next_pt(path[path_idx][0], path[path_idx][1],
                              path[path_idx][2]);
    ::Eigen::Vector3d diff = (next_pt - curr_pt);
    double dist_next = diff.norm();
    if (dist_next > limit_dist) {
      // sample the next point along the line between the current point and
      // the next point
      curr_pt = curr_pt + limit_dist * diff / dist_next;
      traj_ref.push_back({curr_pt(0), curr_pt(1), curr_pt(2)});
      ref_idx = ref_idx + 1;

      // reset limit distance but with deceleration
      limit_dist = ::std::max(0.0, samp_dist - path_vel_dec_ * dt_);
    } else {
      // set current point to the next path point
      curr_pt = next_pt;

      // increment path index and check if the next point is the last point
      path_idx = path_idx + 1;
      if (path_idx == int(path.size())) {
        // fill the remaining points of traj_ref with this point and return it
        for (int i = ref_idx; i < n_hor_; i++) {
          traj_ref.push_back(path.back());
        }
        return traj_ref;
      }

      // remove the traversed distance from the limit distance
      limit_dist = limit_dist - dist_next;
    }
  }

  // return reference trajectory
  return traj_ref;
}

::std::vector<::std::vector<double>>
Agent::KeepOnlyFreeReference(::std::vector<::std::vector<double>> &traj_ref) {
  // get the latest version of the voxel grid
  voxel_grid_mtx_.lock();
  ::voxel_grid_util::VoxelGrid vg_util = voxel_grid_;
  voxel_grid_mtx_.unlock();

  // declare the final reference trajectory
  ::std::vector<::std::vector<double>> traj_ref_final;
  traj_ref_final.push_back(traj_ref.front());

  // go through each point of the trajectory and check if it is free; once we
  // encounter an unknown voxel then take the last free point and duplicate it
  // until the end
  for (int i = 1; i < traj_ref.size(); i++) {
    ::std::vector<double> pt = traj_ref[i];
    int8_t vox_value =
        vg_util.GetVoxelGlobal(::Eigen::Vector3d(pt[0], pt[1], pt[2]));
    if (vox_value == ENV_BUILDER_UNK || vox_value == ENV_BUILDER_OCC) {
      // we fill the rest of traj_ref_final with the last point
      for (int j = i; j < traj_ref.size(); j++) {
        traj_ref_final.push_back(traj_ref_final.back());
      }
      return traj_ref_final;
    }
    traj_ref_final.push_back(pt);
  }
  return traj_ref_final;
}

double Agent::ComputePathVelocity(::std::vector<::std::vector<double>> &path) {
  // define path velocity
  double path_vel = path_vel_max_;

  // path start eigen vector
  ::Eigen::Vector3d path_start(path[0][0], path[0][1], path[0][2]);

  // get the latest version of the voxel grid
  voxel_grid_mtx_.lock();
  ::voxel_grid_util::VoxelGrid vg_util = voxel_grid_;
  voxel_grid_mtx_.unlock();

  // go through each segment of the path and compute its limit on the path
  for (int i = 0; i < int(path.size()) - 1; i++) {
    ::Eigen::Vector3d start = vg_util.GetCoordLocal(
        ::Eigen::Vector3d(path[i][0], path[i][1], path[i][2]));
    ::Eigen::Vector3d end = vg_util.GetCoordLocal(
        ::Eigen::Vector3d(path[i + 1][0], path[i + 1][1], path[i + 1][2]));
    ::Eigen::Vector3d collision_pt;
    ::std::vector<::Eigen::Vector3d> visited_points;
    double max_dist_raycast = (start - end).norm();
    bool line_clear = ::path_finding_util::IsLineClear(
        start, end, vg_util, max_dist_raycast, collision_pt, visited_points);

    // add the start to the visited points
    visited_points.push_back(start);
    if (line_clear) {
      /* go through each visited voxel (integer coordinates in the local grid)
       and compute the path velocity limit of each one; if it's smaller than
       path_vel, then set path_vel to the new minimum path velocity; this does
       not include the start point  of the raycasting */
      for (const ::Eigen::Vector3d &pt : visited_points) {
        // get the value of the voxel/visited point and the distance of the
        // voxel to the start point
        /* ::std::cout << "visited pt: " << pt.transpose() << ::std::endl; */
        double voxel_val = double(vg_util.GetVoxelInt(pt));
        if (voxel_val == -1) {
          voxel_val = 100;
        }

        double dist_start = (path_start - pt).norm() * vg_util.GetVoxSize();

        // use the heuristic to compute the path velocity limit
        double path_vel_tmp = GetVelocityLimit(voxel_val, dist_start);

        // ::std::cout << "voxel_val: " << voxel_val << ::std::endl;
        // ::std::cout << "dist_start(no obstacles): " << dist_start <<
        // ::std::endl;
        /* ::std::cout << "path_vel_tmp: " << path_vel_tmp << ::std::endl; */

        // update the path_vel
        if (path_vel_tmp < path_vel) {
          path_vel = path_vel_tmp;
          // ::std::cout << "path_vel_tmp: no obstacles" << path_vel_tmp <<
          // ::std::endl;
        }
      }
    } else {
      // look at the collision point and use it to limit the speed
      int8_t voxel_val = vg_util.GetVoxelInt(collision_pt);
      double dist_start = (start - collision_pt).norm();
      double path_vel_tmp = GetVelocityLimit(voxel_val, dist_start);
      // ::std::cout << "dist_start(obstacles): " << dist_start << ::std::endl;
      if (path_vel_tmp < path_vel) {
        path_vel = path_vel_tmp;
        // ::std::cout << "path_vel_tmp: obstacles" << path_vel_tmp <<
        // ::std::endl;
      }

      // stop the loop after the collision
      break; //
    }
  }

  //  go through each other robot and calculate the min_vel
  for (int i = 0; i < traj_curr_.size(); i++) {
    ::Eigen::Vector3d start(traj_curr_[i][0], traj_curr_[i][1],
                            traj_curr_[i][2]);
    ::Eigen::Vector3d start_vel(traj_curr_[i][3], traj_curr_[i][4],
                                traj_curr_[i][5]);
    for (int j = 0; j < n_rob_; j++) {
      if (j == id_)
        continue;
      // get the last trajectory of the agent
      ::multi_agent_planner_msgs::msg::Trajectory traj = traj_other_agents_[j];
      if (traj.states.size() != 0) {
        Vec3f pos_other(traj.states[i].position[0], traj.states[i].position[1],
                        traj.states[i].position[2]);
        double dist_between = (start - pos_other).norm();
        Vec3f vel_other(traj.states[i].velocity[0], traj.states[i].velocity[1],
                        traj.states[i].velocity[2]);
        double relative_direction =
            (start - pos_other).dot(start_vel - vel_other);
        double thres_passby = 0;
        double voxel_val_between =
            100 *
            pow(sens_other_agents_, i); // regard other robots as obstacles
        // the further the horizon, the fewer the voxel val
        double path_vel_tmp = GetVelocityLimit(voxel_val_between, dist_between);
        if (path_vel_tmp < path_vel) {
          path_vel = path_vel_tmp;
        }
      }
    }
  }
  return path_vel;
}

double Agent::GetVelocityLimit(double occ_val, double dist_start) {
  // compute linear factor
  if (occ_val < 0)
    occ_val = 0;
  if (occ_val > 100)
    occ_val = 100;
  // double alpha = 1 - (1 - 1 / exp(sens_pot_ * occ_val)) *
  //                        (1 / exp(sens_dist_ * dist_start));
  double alpha =
      (1 - pow(occ_val / 100, sens_pot_) * (1 / exp(sens_dist_ * dist_start)));
  double path_vel = path_vel_min_ + (path_vel_max_ - path_vel_min_) * alpha;
  return path_vel;
}

void Agent::ClearBoundary(::voxel_grid_util::VoxelGrid &voxel_grid) {
  ::Eigen::Vector3i dim = voxel_grid.GetDim();
  int x_max = dim[0] - 1;
  int y_max = dim[1] - 1;
  int z_max = dim[2] - 1;

  for (int j = 0; j <= y_max; j++) {
    for (int k = 0; k <= z_max; k++) {
      ::Eigen::Vector3i pt_1(0, j, k);
      ::Eigen::Vector3i pt_2(x_max, j, k);
      voxel_grid.SetVoxelInt(pt_1, 0);
      voxel_grid.SetVoxelInt(pt_2, 0);
    }
  }

  for (int i = 0; i <= x_max; i++) {
    for (int k = 0; k <= z_max; k++) {
      ::Eigen::Vector3i pt_1(i, 0, k);
      ::Eigen::Vector3i pt_2(i, y_max, k);
      voxel_grid.SetVoxelInt(pt_1, 0);
      voxel_grid.SetVoxelInt(pt_2, 0);
    }
  }

  // for now dont clear the roof and the floor because it causes some
  // issues due to the fact that the z dimension of the grid is much
  // smaller then the other dimensions
  /* for (int i = 0; i < x_max; i++) { */
  /*   for (int j = 0; j < y_max; j++) { */
  /*     ::Eigen::Vector3i pt_1(i, j, 0); */
  /*     ::Eigen::Vector3i pt_2(i, j, z_max); */
  /*     voxel_grid.SetVoxelInt(pt_1, 0); */
  /*     voxel_grid.SetVoxelInt(pt_2, 0); */
  /*   } */
  /* } */
}

// Add this new function implementation:

void Agent::ClearInitialPositionVoxels(
    ::voxel_grid_util::VoxelGrid &voxel_grid) {
  // Define the clearance box dimensions around initial position
  const double clear_xy = kInitClearXY; // ±1.0m in X and Y (forward/lateral)
  const double clear_z = kInitClearZ;   // ±0.3m in Z (vertical)

  // Get the initial position
  ::Eigen::Vector3d init_pos(state_ini_[0], state_ini_[1], state_ini_[2]);

  // Get voxel grid properties
  double voxel_size = voxel_grid.GetVoxSize();
  ::Eigen::Vector3d origin = voxel_grid.GetOrigin();
  ::Eigen::Vector3i dim = voxel_grid.GetDim();

  // Calculate the bounding box in world coordinates
  ::Eigen::Vector3d min_bound =
      init_pos - ::Eigen::Vector3d(clear_xy, clear_xy, clear_z);
  ::Eigen::Vector3d max_bound =
      init_pos + ::Eigen::Vector3d(clear_xy, clear_xy, clear_z);

  // Convert to voxel indices
  ::Eigen::Vector3i min_idx, max_idx;
  for (int i = 0; i < 3; i++) {
    min_idx[i] = ::std::max(0, static_cast<int>(::std::floor(
                                   (min_bound[i] - origin[i]) / voxel_size)));
    max_idx[i] =
        ::std::min(dim[i] - 1, static_cast<int>(::std::floor(
                                   (max_bound[i] - origin[i]) / voxel_size)));
  }

  // Iterate through voxels in the bounding box and clear unknown ones
  for (int x = min_idx[0]; x <= max_idx[0]; x++) {
    for (int y = min_idx[1]; y <= max_idx[1]; y++) {
      for (int z = min_idx[2]; z <= max_idx[2]; z++) {
        ::Eigen::Vector3i voxel_idx(x, y, z);
        int8_t voxel_val = voxel_grid.GetVoxelInt(voxel_idx);
        // Only clear if the voxel is unknown (not occupied)
        if (voxel_val == ENV_BUILDER_UNK) {
          voxel_grid.SetVoxelInt(voxel_idx, ENV_BUILDER_FREE);
        }
      }
    }
  }
}

double Agent::GetDistanceSquared(::std::vector<double> &p1,
                                 ::std::vector<double> &p2) {
  double distance = (p1[0] - p2[0]) * (p1[0] - p2[0]) +
                    (p1[1] - p2[1]) * (p1[1] - p2[1]) +
                    (p1[2] - p2[2]) * (p1[2] - p2[2]);
  return distance;
}

bool Agent::IsOnSegment(::std::vector<double> &pt, ::std::vector<double> &s_1,
                        ::std::vector<double> &s_2) {
  // compute distances between all points
  double dist_pt_s_1 = ::std::sqrt(GetDistanceSquared(pt, s_1));
  double dist_pt_s_2 = ::std::sqrt(GetDistanceSquared(pt, s_2));
  double dist_s_1_s_2 = ::std::sqrt(GetDistanceSquared(s_1, s_2));

  // check if the distance are such the pt is on the segment between s_1 and
  // s_2
  if (::std::abs(dist_pt_s_1 + dist_pt_s_2 - dist_s_1_s_2) < 1e-6) {
    // check the dot product between s_1-pt and s_2-pt is negative
    ::std::vector<double> s_1_pt = {pt[0] - s_1[0], pt[1] - s_1[1],
                                    pt[2] - s_1[2]};
    ::std::vector<double> s_2_pt = {pt[0] - s_2[0], pt[1] - s_2[1],
                                    pt[2] - s_2[2]};
    if (DotProduct(s_1_pt, s_2_pt) <= 0) {
      return true;
    }
  }
  return false;
}

double Agent::DotProduct(::std::vector<double> &v_1,
                         ::std::vector<double> &v_2) {
  return v_1[0] * v_2[0] + v_1[1] * v_2[1] + v_1[2] * v_2[2];
}

::std::vector<double>
Agent::GetIntermediateGoal(::std::vector<double> &goal,
                           ::voxel_grid_util::VoxelGrid &voxel_grid) {
  // get goal position in grid frame
  ::Eigen::Vector3d goal_grid_frame;
  ::Eigen::Vector3d origin = voxel_grid.GetOrigin();
  goal_grid_frame[0] = goal[0] - origin[0];
  goal_grid_frame[1] = goal[1] - origin[1];
  goal_grid_frame[2] = goal[2] - origin[2];

  // get real dimension of the grid
  ::Eigen::Vector3i dim = voxel_grid.GetDim();
  double voxel_size = voxel_grid.GetVoxSize();
  ::Eigen::Vector3d dim_real(dim[0] * voxel_size, dim[1] * voxel_size,
                             dim[2] * voxel_size);

  // first test if goal is inside the grid
  if (goal_grid_frame(0) < dim_real(0) && goal_grid_frame(0) > 0 &&
      goal_grid_frame(1) < dim_real(1) && goal_grid_frame(1) > 0 &&
      goal_grid_frame(2) < dim_real(2) && goal_grid_frame(2) > 0) {
    return goal;
  } else {
    // if the goal is outside the grid find the intersection with the grid
    // first find the center of the grid
    ::Eigen::Vector3d center_pos((dim[0] / 2 + 0.5) * voxel_size,
                                 (dim[1] / 2 + 0.5) * voxel_size,
                                 (dim[2] / 2 + 0.5) * voxel_size);

    // then find the direction between the center of the grid and the goal
    ::Eigen::Vector3d ray_dir = goal_grid_frame - center_pos;
    ray_dir.normalize();

    // get intersection with the edge of the grid
    double min_dim = voxel_size * ::std::min(std::min(dim[0], dim[1]), dim[2]);
    ::Eigen::Vector3d sampled_point = center_pos + (min_dim / 2) * ray_dir;
    int n_it = 0;
    while (n_it < 100) {
      if (sampled_point(0) > dim_real(0) || sampled_point(1) > dim_real(1) ||
          sampled_point(2) > dim_real(2) || sampled_point(0) < 0 ||
          sampled_point(1) < 0 || sampled_point(2) < 0) {
        sampled_point = sampled_point - 0.5 * voxel_size * ray_dir;
        break;
      }
      sampled_point = sampled_point + 0.5 * voxel_size * ray_dir;
    }
    ::std::vector<double> goal_fin = {sampled_point[0] + origin[0],
                                      sampled_point[1] + origin[1],
                                      sampled_point[2] + origin[2]};
    return goal_fin;
  }
}

void Agent::SaveAndDisplayCompTime(::std::vector<double> &comp_time,
                                   ::std::string &filename) {
  if (save_stats_) {
    // save file
    ::std::string filename_full = "/tmp/planner_logs/" + filename;
    ::std::ofstream myfile;
    myfile.open(filename_full);
    for (int i = 0; i < int(comp_time.size()); i++) {
      myfile << ::std::fixed << comp_time[i] << ",";
    }
    myfile.close();
  }

  // compute and display min, max and mean
  ::std::cout << filename << ": ";
  double max_t = 0;
  double min_t = 1e10;
  double sum_t = 0;
  for (int i = 0; i < int(comp_time.size()); i++) {
    if (comp_time[i] > max_t) {
      max_t = comp_time[i];
    }
    if (comp_time[i] < min_t) {
      min_t = comp_time[i];
    }
    sum_t = sum_t + comp_time[i];
  }
  ::std::cout << ::std::endl << "mean: " << sum_t / comp_time.size();
  ::std::cout << ::std::endl << "max: " << max_t;
  ::std::cout << ::std::endl << "min: " << min_t << ::std::endl;
}

void Agent::SaveStateHistory() {
  if (save_stats_) {
    // one each row, first save the time then the state
    ::std::string filename =
        "/tmp/planner_logs/state_hist_" + ::std::to_string(id_) + ".csv";
    ::std::ofstream myfile;
    myfile.open(filename);
    for (int i = 0; i < int(state_hist_.size()); i++) {
      ::std::vector<double> state = state_hist_[i];
      myfile << ::std::fixed << state_hist_stamp_[i] << ",";
      for (int j = 0; j < int(state.size()); j++) {
        myfile << ::std::fixed << state[j];
        if (j != int(state.size()) - 1) {
          myfile << ",";
        }
      }
      myfile << ::std::endl;
    }
    myfile.close();
  }

  // display velocity stats
  double vel_average = 0;
  double vel_max = 0;
  for (auto state : state_hist_) {
    double vel = ::std::sqrt(state[3] * state[3] + state[4] * state[4] +
                             state[5] * state[5]);
    vel_average += vel;
    if (vel > vel_max) {
      vel_max = vel;
    }
  }
  vel_average /= double(state_hist_.size());
  ::std::cout << ::std::endl << "velocity for agent: " << id_;
  ::std::cout << ::std::endl << "mean: " << vel_average;
  ::std::cout << ::std::endl << "max: " << vel_max << ::std::endl;
}

void Agent::SaveAndDisplayCommunicationLatency() {
  // go through all agents and compute the average and max communication
  // latency
  ::std::vector<double> com_latency_mean;
  com_latency_mean.resize(n_rob_);
  ::std::vector<double> com_latency_max;
  com_latency_max.resize(n_rob_);

  double total_mean = 0;
  double total_max = 0;
  for (int i = 0; i < n_rob_; i++) {
    if (i != id_) {
      ::std::vector<double> com_latency_i = com_latency_ms_[i];
      double lat_mean = 0;
      double lat_max = 0;
      for (auto lat : com_latency_i) {
        lat_mean = lat_mean + lat;
        if (lat > lat_max) {
          lat_max = lat;
        }
      }
      com_latency_mean[i] = lat_mean / double(com_latency_i.size());
      com_latency_max[i] = lat_max;
      total_mean = total_mean + com_latency_mean[i];
      if (com_latency_max[i] > total_max) {
        total_max = com_latency_max[i];
      }
    }
  }
  total_mean = total_mean / (n_rob_ - 1);

  ::std::cout << "communication latency (ms) for agent " << id_
              << ": mean: " << total_mean << " max: " << total_max
              << ::std::endl;

  if (save_stats_) {
    ::std::string filename =
        "/tmp/planner_logs/com_latency_" + ::std::to_string(id_) + ".csv";
    ::std::ofstream myfile;
    myfile.open(filename);
    for (int i = 0; i < n_rob_; i++) {
      if (i != id_) {
        ::std::vector<double> com_latency_i = com_latency_ms_[i];
        for (auto lat : com_latency_i) {
          myfile << ::std::fixed << lat << ",";
        }
        myfile << ::std::endl;
      }
    }
    myfile.close();
  }
}

GRBModel Agent::InitializeGurobi(GRBEnv &env) {
  if (!gurobi_verbose_) {
    env.set(GRB_IntParam_OutputFlag, 0);
  }
  env.start();
  return GRBModel(env);
}

void Agent::CreateGurobiModel() {
  // create temporary variables
  ::std::vector<GRBVar> tmp_vars;

  // add state variables to model
  for (int i = 0; i < (n_hor_ + 1); i++) {
    for (int j = 0; j < n_x_; j++) {
      if (i == n_hor_ && j >= 3) { //  && j<=5
        tmp_vars.push_back(
            model_.addVar(0.0, 0.0, 0.0, GRB_CONTINUOUS,
                          "x_" + ::std::to_string(i) + ::std::to_string(j)));
      } else {
        tmp_vars.push_back(
            model_.addVar(x_lb_[j], x_ub_[j], 0.0, GRB_CONTINUOUS,
                          "x_" + ::std::to_string(i) + ::std::to_string(j)));
      }
    }
    x_grb_.push_back(tmp_vars);
    tmp_vars.clear();
  }

  // add control variable to model + add them to the objective function
  for (int i = 0; i < n_hor_; i++) {
    for (int j = 0; j < n_u_; j++) {
      tmp_vars.push_back(
          model_.addVar(u_lb_[j], u_ub_[j], 0.0, GRB_CONTINUOUS,
                        "u_" + ::std::to_string(i) + ::std::to_string(j)));
      obj_grb_ = obj_grb_ + r_u_ * tmp_vars[j] * tmp_vars[j];
    }
    u_grb_.push_back(tmp_vars);
    tmp_vars.clear();
  }

  // add binary variables to model
  for (int i = 0; i < n_hor_; i++) {
    for (int j = 0; j < poly_hor_; j++) {
      tmp_vars.push_back(
          model_.addVar(-GRB_INFINITY, GRB_INFINITY, 0.0, GRB_BINARY,
                        "b_" + ::std::to_string(i) + ::std::to_string(j)));
    }
    b_grb_.push_back(tmp_vars);
    tmp_vars.clear();
  }

  // slack of the inter-agent rows, per state (only with join_planes / pair_slack_max)
  if (join_planes_) {
    for (int i = 0; i <= n_hor_; i++)
      ep_slack_grb_.push_back(model_.addVar(0.0, GRB_INFINITY, 0.0, GRB_CONTINUOUS, "ep_slack_" + ::std::to_string(i)));
  }
  if (pair_slack_max_ > 0) {
    for (int i = 0; i <= n_hor_; i++)
      cap_slack_grb_.push_back(model_.addVar(0.0, pair_slack_max_, 0.0, GRB_CONTINUOUS, "cap_slack_" + ::std::to_string(i)));
  }

  // add alpha to constrain first state between predicted and actual
  alpha_pos_grb_ = model_.addVar(0.0, 1.0, 0.0, GRB_CONTINUOUS, "alpha_pos");
  alpha_vel_grb_ = model_.addVar(0.0, 1.0, 0.0, GRB_CONTINUOUS, "alpha_vel");

  // add dyn constraints
  GRBLinExpr x_expr[n_x_];
  for (int i = 0; i < n_hor_; i++) {
    GRBLinExpr mod_final[n_x_];
    for (int j = 0; j < n_x_; j++) {
      x_expr[j] = GRBLinExpr(x_grb_[i][j]);
    }
    GRBLinExpr *k1 = ModelODE(x_expr, u_grb_[i]);
    if (rk4_ == true) {
      GRBLinExpr tmp[n_x_];
      for (int j = 0; j < n_x_; j++) {
        tmp[j] = x_expr[j] + (dt_ / 2) * k1[j];
      }
      GRBLinExpr *k2 = ModelODE(tmp, u_grb_[i]);
      for (int j = 0; j < n_x_; j++) {
        tmp[j] = x_expr[j] + (dt_ / 2) * k2[j];
      }
      GRBLinExpr *k3 = ModelODE(tmp, u_grb_[i]);
      for (int j = 0; j < n_x_; j++) {
        tmp[j] = x_expr[j] + dt_ * k3[j];
      }
      GRBLinExpr *k4 = ModelODE(tmp, u_grb_[i]);
      for (int j = 0; j < n_x_; j++) {
        mod_final[j] = (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) / 6;
      }
    } else {
      for (int j = 0; j < n_x_; j++) {
        mod_final[j] = k1[j];
      }
    }

    for (int j = 0; j < n_x_; j++) {
      model_.addConstr(GRBLinExpr(x_grb_[i + 1][j], 1.0) ==
                           GRBLinExpr(x_grb_[i][j], 1.0) + dt_ * mod_final[j],
                       "dyn_constr_" + ::std::to_string(i) +
                           ::std::to_string(j));
    }
  }

  // add safety planes constraints
  int p_idx = 0; // Index for constraint naming
  for (const auto &plane : this->safety_planes_) {
    // The constraint from the safety_checker is:
    // a*x + b*y + c*z + d <= 0
    // plane.normal.x * x + plane.normal.y * y + plane.normal.z * z <=
    // -plane.d

    // We must apply this static constraint to EVERY point in the trajectory
    for (int i = 0; i < (n_hor_ + 1); i++) {
      GRBLinExpr plane_expr = 0;
      plane_expr += plane.normal.x * x_grb_[i][0]; // Assumes [0] is pos_x
      plane_expr += plane.normal.y * x_grb_[i][1]; // Assumes [1] is pos_y
      plane_expr += plane.normal.z * x_grb_[i][2]; // Assumes [2] is pos_z

      // Add the constraint to the model
      model_.addConstr(plane_expr, GRB_LESS_EQUAL, -plane.d,
                       "safety_plane_" + std::to_string(i) +
                           std::to_string(p_idx));
    }
    p_idx++;
  }
}

GRBLinExpr *Agent::ModelODE(GRBLinExpr *x_expr, ::std::vector<GRBVar> &u_i) {
  GRBLinExpr *res = new GRBLinExpr[9];
  res[0] = x_expr[3];
  res[1] = x_expr[4];
  res[2] = x_expr[5];
  res[3] = x_expr[6] - drag_coeff_[0] * x_expr[3];
  res[4] = x_expr[7] - drag_coeff_[1] * x_expr[4];
  res[5] = x_expr[8] - drag_coeff_[2] * x_expr[5];
  res[6] = u_i[0];
  res[7] = u_i[1];
  res[8] = u_i[2];
  return res;
}

void Agent::InitializePlannerParameters() {
  // initialze lower and upper bounds
  if (n_x_ == 6) {
    // acceleration control
    x_lb_ = {-GRB_INFINITY, -GRB_INFINITY, -GRB_INFINITY,
             -max_vel_,     -max_vel_,     -max_vel_};
    x_ub_ = {GRB_INFINITY, GRB_INFINITY, GRB_INFINITY,
             max_vel_,     max_vel_,     max_vel_};
    u_lb_ = {min_acc_xy_, min_acc_xy_, min_acc_z_};
    u_ub_ = {max_acc_xy_, max_acc_xy_, max_acc_z_};
  } else if (n_x_ == 9) {
    // jerk control
    x_lb_ = {-GRB_INFINITY, -GRB_INFINITY, -GRB_INFINITY, -max_vel_, -max_vel_,
             -max_vel_,     min_acc_xy_,   min_acc_xy_,   min_acc_z_};
    x_ub_ = {GRB_INFINITY, GRB_INFINITY, GRB_INFINITY, max_vel_,  max_vel_,
             max_vel_,     max_acc_xy_,  max_acc_xy_,  max_acc_z_};
    u_lb_ = {-max_jerk_, -max_jerk_, -max_jerk_};
    u_ub_ = {max_jerk_, max_jerk_, max_jerk_};
  }
}

void Agent::DeclareRosParameters() {
  // declare grid parameters
  declare_parameter("get_grid_service_name",
                    "/env_builder_node/get_voxel_grid");
  declare_parameter("voxel_grid_range", ::std::vector<double>(3, 10.0));
  declare_parameter("publish_voxel_grid", false);
  declare_parameter("voxel_grid_update_period", 0.1);
  declare_parameter("use_mapping_util", true);
  declare_parameter("gurobi_verbose", true);

  // declare planner paramters
  declare_parameter("topic_name", "agent");
  declare_parameter("world_frame", "world");
  declare_parameter("n_rob", 1);
  declare_parameter("relloc_agents", ::std::vector<int64_t>{});
  declare_parameter("ignored_agents", ::std::vector<int64_t>{});
  declare_parameter("agent_frames", ::std::vector<::std::string>{});
  declare_parameter("tracked_topic", "");
  declare_parameter("tracked_timeout_s", 0.5);
  declare_parameter("pair_planes_linear", false);
  declare_parameter("join_planes", false);
  declare_parameter("join_slack_weight", 1.0e4);
  declare_parameter("pair_slack_max", 0.0);
  declare_parameter("id", 0);
  declare_parameter("n_x", 9);
  declare_parameter("n_u", 3);
  declare_parameter("n_hor", 7);
  declare_parameter("dt", 0.1);
  declare_parameter("path_vel_min", 4.5);
  declare_parameter("path_vel_max", 4.5);
  declare_parameter("sens_dist", 1.0);
  declare_parameter("sens_pot", 1.0);
  declare_parameter("sens_other_agents", 1.0);
  declare_parameter("path_vel_dec", 0.1);
  declare_parameter("traj_ref_points_to_keep", 10);
  declare_parameter("rk4", false);
  declare_parameter("step_plan", 1);
  declare_parameter("thresh_dist", 0.2);
  declare_parameter("poly_hor", 3);
  declare_parameter("n_it_decomp", 42);
  declare_parameter("use_cvx", true);
  declare_parameter("use_cvx_new", false);
  declare_parameter("drone_radius", 0.3);
  declare_parameter("drone_z_offset", 0.3);
  declare_parameter("path_infl_dist", 0.3);
  declare_parameter("com_latency", 0.0);
  declare_parameter("r_u", 0.01);
  declare_parameter("r_x", ::std::vector<double>(9, 0.0));
  declare_parameter("r_n", ::std::vector<double>(9, 0.0));
  declare_parameter("max_vel", 9.5);
  declare_parameter("max_acc_z", 30.0);
  declare_parameter("min_acc_z", -30.0);
  declare_parameter("max_acc_xy", 30.0);
  declare_parameter("min_acc_xy", -30.0);
  declare_parameter("max_jerk", 60.0);
  declare_parameter("mass", 1.0);
  declare_parameter("yaw_idx", 3);
  declare_parameter("k_p_yaw", 1.0);
  declare_parameter("drag_coeff", ::std::vector<double>(3, 0.0));
  declare_parameter("state_ini", ::std::vector<double>(6, 0.0));
  declare_parameter("goal", ::std::vector<double>(3, 0.0));
  declare_parameter("planner_verbose", false);
  declare_parameter("save_stats", false);
  declare_parameter("packet_loss_percentage", 0.0);
  declare_parameter("communication_delay", 0.0);
  declare_parameter("dmp_search_rad", 0.0);
  declare_parameter("dmp_n_it", 1);
  declare_parameter("path_planning_period", 0.1);
  declare_parameter("remove_corners", false);
  declare_parameter("planning_active", false);
  declare_parameter("use_safety_planes", true);
  declare_parameter("use_state_estimate", false);
  declare_parameter("error_threshold", 0.25);
  declare_parameter("r_alpha_pos", 1000.0);
  declare_parameter("r_alpha_vel", 1000.0);
  declare_parameter("sim_noise_std", 0.0);
  declare_parameter("corridor_border", 0.4);
}

void Agent::InitializeRosParameters() {
  // initialize grid service subscription
  get_grid_service_name_ = get_parameter("get_grid_service_name").as_string();
  voxel_grid_range_ = get_parameter("voxel_grid_range").as_double_array();
  publish_voxel_grid_ = get_parameter("publish_voxel_grid").as_bool();
  voxel_grid_update_period_ =
      get_parameter("voxel_grid_update_period").as_double();
  use_mapping_util_ = get_parameter("use_mapping_util").as_bool();
  gurobi_verbose_ = get_parameter("gurobi_verbose").as_bool();

  // initialize planner paramters
  topic_name_ = get_parameter("topic_name").as_string();
  world_frame_ = get_parameter("world_frame").as_string();
  n_rob_ = get_parameter("n_rob").as_int();
  relloc_agent_.assign(n_rob_, false);
  ignored_agent_.assign(n_rob_, false);
  // copies: as_integer_array() refers into the Parameter that get_parameter() returns, which a range-for over it would destroy
  // before the loop (the loop then read freed memory and set nothing)
  const ::std::vector<int64_t> relloc_list = get_parameter("relloc_agents").as_integer_array();
  const ::std::vector<int64_t> ignored_list = get_parameter("ignored_agents").as_integer_array();
  for (const int64_t k : relloc_list) {
    if (k >= 0 && k < n_rob_) relloc_agent_[k] = true;
  }
  for (const int64_t k : ignored_list) {
    if (k >= 0 && k < n_rob_) ignored_agent_[k] = true;
  }
  agent_frames_ = get_parameter("agent_frames").as_string_array();
  tracked_topic_ = get_parameter("tracked_topic").as_string();
  tracked_timeout_s_ = get_parameter("tracked_timeout_s").as_double();
  pair_planes_linear_ = get_parameter("pair_planes_linear").as_bool();
  join_planes_ = get_parameter("join_planes").as_bool();
  join_slack_weight_ = get_parameter("join_slack_weight").as_double();
  pair_slack_max_ = get_parameter("pair_slack_max").as_double();
  tracked_set_.assign(n_rob_, false);
  tracked_now_.assign(n_rob_, true);
  id_ = get_parameter("id").as_int();
  n_x_ = get_parameter("n_x").as_int();
  n_u_ = get_parameter("n_u").as_int();
  n_hor_ = get_parameter("n_hor").as_int();
  dt_ = get_parameter("dt").as_double();
  path_vel_min_ = get_parameter("path_vel_min").as_double();
  path_vel_max_ = get_parameter("path_vel_max").as_double();
  sens_dist_ = get_parameter("sens_dist").as_double();
  sens_pot_ = get_parameter("sens_pot").as_double();
  sens_other_agents_ = get_parameter("sens_other_agents").as_double();
  path_vel_dec_ = get_parameter("path_vel_dec").as_double();
  traj_ref_points_to_keep_ = get_parameter("traj_ref_points_to_keep").as_int();
  rk4_ = get_parameter("rk4").as_bool();
  step_plan_ = get_parameter("step_plan").as_int();
  thresh_dist_ = get_parameter("thresh_dist").as_double();
  poly_hor_ = get_parameter("poly_hor").as_int();
  n_it_decomp_ = get_parameter("n_it_decomp").as_int();
  use_cvx_ = get_parameter("use_cvx").as_bool();
  use_cvx_new_ = get_parameter("use_cvx_new").as_bool();
  drone_radius_ = get_parameter("drone_radius").as_double();
  drone_z_offset_ = get_parameter("drone_z_offset").as_double();
  path_infl_dist_ = get_parameter("path_infl_dist").as_double();
  r_u_ = get_parameter("r_u").as_double();
  r_x_ = get_parameter("r_x").as_double_array();
  r_n_ = get_parameter("r_n").as_double_array();
  max_vel_ = get_parameter("max_vel").as_double();
  max_acc_z_ = get_parameter("max_acc_z").as_double();
  min_acc_z_ = get_parameter("min_acc_z").as_double();
  max_acc_xy_ = get_parameter("max_acc_xy").as_double();
  min_acc_xy_ = get_parameter("min_acc_xy").as_double();
  max_jerk_ = get_parameter("max_jerk").as_double();
  drag_coeff_ = get_parameter("drag_coeff").as_double_array();
  mass_ = get_parameter("mass").as_double();
  yaw_idx_ = get_parameter("yaw_idx").as_int();
  k_p_yaw_ = get_parameter("k_p_yaw").as_double();
  state_ini_ = get_parameter("state_ini").as_double_array();
  goal_curr_ = get_parameter("goal").as_double_array();
  planner_verbose_ = get_parameter("planner_verbose").as_bool();
  save_stats_ = get_parameter("save_stats").as_bool();
  packet_loss_percentage_ = get_parameter("packet_loss_percentage").as_double();
  communication_delay_ = get_parameter("communication_delay").as_double();
  dmp_search_rad_ = get_parameter("dmp_search_rad").as_double();
  dmp_n_it_ = get_parameter("dmp_n_it").as_int();
  path_planning_period_ = get_parameter("path_planning_period").as_double();
  remove_corners_ = get_parameter("remove_corners").as_bool();
  planning_active_ = get_parameter("planning_active").as_bool();
  use_safety_planes_ = get_parameter("use_safety_planes").as_bool();
  use_state_estimate_ = get_parameter("use_state_estimate").as_bool();
  error_threshold_ = get_parameter("error_threshold").as_double();
  r_alpha_pos_ = get_parameter("r_alpha_pos").as_double();
  r_alpha_vel_ = get_parameter("r_alpha_vel").as_double();
  sim_noise_std_ = get_parameter("sim_noise_std").as_double();
  corridor_border_ = get_parameter("corridor_border").as_double();
}

void Agent::VoxelGridResponseCallback(
    ::rclcpp::Client<::env_builder_msgs::srv::GetVoxelGrid>::SharedFuture
        future) {
  auto status = future.wait_for(::std::chrono::seconds(1));
  if (status == ::std::future_status::ready) {
    // store the data descriptions
    ::env_builder_msgs::msg::VoxelGridStamped voxel_grid_stamped =
        future.get()->voxel_grid_stamped;
    voxel_grid_mtx_.lock();
    voxel_grid_ =
        ::mapping_util::ConvertVGMsgToVGUtil(voxel_grid_stamped.voxel_grid);
    if (planning_active_ && init_clear_active_) {
      ClearInitialPositionVoxels(voxel_grid_);
    }
    voxel_grid_mtx_.unlock();

    voxel_grid_ready_ = true;
    if (planner_verbose_) {
      RCLCPP_INFO(get_logger(), "Received the voxel grid");
    }
    if (publish_voxel_grid_) {
      PublishVoxelGrid();
    }
  }
}

void Agent::GetVoxelGridAsync() {
  auto request =
      ::std::make_shared<::env_builder_msgs::srv::GetVoxelGrid::Request>();
  if (state_curr_.empty()) {
    request->position[0] = state_ini_[0];
    request->position[1] = state_ini_[1];
    request->position[2] = state_ini_[2];
  } else {
    request->position[0] = state_curr_[0];
    request->position[1] = state_curr_[1];
    request->position[2] = state_curr_[2];
  }
  request->range[0] = voxel_grid_range_[0];
  request->range[1] = voxel_grid_range_[1];
  request->range[2] = voxel_grid_range_[2];

  while (!voxel_grid_client_->wait_for_service(::std::chrono::seconds(1))) {
    if (!::rclcpp::ok()) {
      RCLCPP_ERROR(get_logger(), "Interrupted while waiting for the get "
                                 "voxel grid service. Exiting.");
      return;
    }
    RCLCPP_INFO(get_logger(),
                "Get voxel grid service not available, waiting again...");
  }
  auto result = voxel_grid_client_->async_send_request(
      request, ::std::bind(&Agent::VoxelGridResponseCallback, this,
                           ::std::placeholders::_1));
}

void Agent::MappingUtilVoxelGridCallback(
    const ::env_builder_msgs::msg::VoxelGridStamped::SharedPtr vg_msg) {

  ::std_msgs::msg::String hb;
  hb.data = "Planner";
  health_pub_->publish(hb);

  ::env_builder_msgs::msg::VoxelGridStamped voxel_grid_stamped = *vg_msg;
  voxel_grid_mtx_.lock();
  voxel_grid_ =
      ::mapping_util::ConvertVGMsgToVGUtil(voxel_grid_stamped.voxel_grid);
  if (planning_active_ && init_clear_active_) {
    ClearInitialPositionVoxels(voxel_grid_);
  }
  voxel_grid_mtx_.unlock();

  voxel_grid_ready_ = true;
  if (planner_verbose_) {
    RCLCPP_INFO(get_logger(), "Received the voxel grid");
  }
  if (publish_voxel_grid_) {
    PublishVoxelGrid();
  }
}

void Agent::GoalCallback(
    const ::geometry_msgs::msg::PointStamped::SharedPtr goal_msg) {
  goal_mtx_.lock();
  goal_curr_.resize(3);
  goal_curr_[0] = goal_msg->point.x;
  goal_curr_[1] = goal_msg->point.y;
  goal_curr_[2] = goal_msg->point.z;
  goal_mtx_.unlock();
}

void Agent::StartPlanningCallback(
    const ::multi_agent_planner_msgs::msg::StartPlanning::SharedPtr
        start_planning_msg) {

  goal_mtx_.lock();
  goal_curr_.resize(3);
  goal_curr_[0] = start_planning_msg->initial_state[0];
  goal_curr_[1] = start_planning_msg->initial_state[1];
  goal_curr_[2] = start_planning_msg->initial_state[2];
  goal_mtx_.unlock();

  // set current state to the initial state
  state_ini_ = start_planning_msg->initial_state;
  state_curr_ = start_planning_msg->initial_state;
  reset_path_ = true;

  RCLCPP_INFO(this->get_logger(), "Starting planning");

  // initialize the current trajectory
  traj_curr_.clear();
  for (int i = 0; i < n_hor_ + 1; i++) {
    traj_curr_.push_back(state_curr_);
  }
  traj_prev_ = traj_curr_;

  // clear voxels around initial position and set planning to active
  init_clear_active_ = true;
  ClearInitialPositionVoxels(voxel_grid_);
  planning_active_ = true;
}

void Agent::StopPlanningCallback(
    const ::multi_agent_planner_msgs::msg::StopPlanning::SharedPtr
        stop_planning_msg) {
  RCLCPP_INFO(this->get_logger(), "Stopping planning");
  // set planning to inactive
  planning_active_ = false;
}

void Agent::PublishVoxelGrid() {
  // copy voxel grid before reading and publishing it
  voxel_grid_mtx_.lock();
  ::voxel_grid_util::VoxelGrid vg_util = voxel_grid_;
  voxel_grid_mtx_.unlock();

  ::Eigen::Vector3d origin_vg = vg_util.GetOrigin();
  ::Eigen::Vector3i dim_vg = vg_util.GetDim();
  double vox_size = vg_util.GetVoxSize();

  ::pcl::PointCloud<::pcl::PointXYZ> cloud_occ;
  ::pcl::PointCloud<::pcl::PointXYZ> cloud_unk;
  ::pcl::PointCloud<::pcl::PointXYZ> cloud_free;

  // add obstacles points to point cloud: one pass over the grid in memory
  // order (x fastest); reading it voxel by voxel with z innermost and bounds
  // checks cost 7.7 ms a map on 10-cm grids; the clouds are the same (only
  // the order of their points differs)
  const auto &data = vg_util.GetData();
  size_t idx = 0;
  for (int k = 0; k < int(dim_vg[2]); k++) {
    for (int j = 0; j < int(dim_vg[1]); j++) {
      for (int i = 0; i < int(dim_vg[0]); i++, idx++) {
        const int val = data[idx];
        if (val != ENV_BUILDER_OCC && val <= ENV_BUILDER_FREE &&
            val != ENV_BUILDER_UNK) {
          continue;
        }
        ::pcl::PointXYZ pt;
        pt.x = i * vox_size + vox_size / 2 + origin_vg[0];
        pt.y = j * vox_size + vox_size / 2 + origin_vg[1];
        pt.z = k * vox_size + vox_size / 2 + origin_vg[2];
        if (val == ENV_BUILDER_OCC) {
          cloud_occ.points.push_back(pt);
        } else if (val > ENV_BUILDER_FREE) {
          // using this to only publish the potential field
          cloud_free.points.push_back(pt);
        } else {
          cloud_unk.points.push_back(pt);
        }
      }
    }
  }

  // create pc message
  auto pc_msg_ = ::std::make_shared<::sensor_msgs::msg::PointCloud2>();

  // publish occupied
  ::pcl::toROSMsg(cloud_occ, *pc_msg_);
  pc_msg_->header.frame_id = world_frame_;
  pc_msg_->header.stamp = now();
  voxel_grid_occ_pub_->publish(*pc_msg_);

  // publish free
  ::pcl::toROSMsg(cloud_free, *pc_msg_);
  pc_msg_->header.frame_id = world_frame_;
  pc_msg_->header.stamp = now();
  voxel_grid_free_pub_->publish(*pc_msg_);

  // publish unknown
  ::pcl::toROSMsg(cloud_unk, *pc_msg_);
  pc_msg_->header.frame_id = world_frame_;
  pc_msg_->header.stamp = now();
  voxel_grid_unk_pub_->publish(*pc_msg_);
}

void Agent::OnShutdown() {
  ::std::string log_dir = "/tmp/planner_logs/";
  try {
    ::std::filesystem::create_directories(log_dir);
  } catch (const ::std::exception &e) {
    ::std::cerr << "Error creating log directory: " << e.what() << ::std::endl;
  }

  // save computation time to csv and display its mean, min, max and std dev
  ::std::string filename = "comp_time_sc_" + ::std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(comp_time_sc_, filename);
  filename = "comp_time_tasc_" + ::std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(comp_time_tasc_, filename);
  filename = "comp_time_opt_" + ::std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(comp_time_opt_, filename);
  filename = "comp_time_tot_" + ::std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(comp_time_tot_, filename);
  filename = "comp_time_tot_wall_" + ::std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(comp_time_tot_wall_, filename);
  filename = "comp_time_path_" + ::std::to_string(id_) + ".csv";
  SaveAndDisplayCompTime(comp_time_path_, filename);

  // save state history
  SaveStateHistory();

  // save and display communication latency
  SaveAndDisplayCommunicationLatency();
}
} // namespace multi_agent_planner
