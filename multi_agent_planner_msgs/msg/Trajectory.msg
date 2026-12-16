# time stamp
builtin_interfaces/Time stamp

# planning start time
float64 planning_start_time

# step time
float64 dt

# state vector
State[] states

# yaw angle (radians)
float64 yaw

# join episodes (planner parameter join_planes, 16 Dec 2026): the agents this one is in a join episode with, and the agents
# whose two previous plans passed this one's check this step (an episode ends when both agents report it passed)
int32[] episode_ids
int32[] clear_ids
