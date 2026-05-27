import math
import pandas as pd

class BicycleModelEstimator:
    """
    Kinematic Bicycle Model for estimating future vehicle states based on VLA predictions.
    Assumes rear-wheel drive / front-wheel steering kinematics.
    """
    def __init__(self, dt=0.5, wheelbase=2.8, max_steer_deg=35.0, max_accel=3.0, max_decel=-8.0):
        self.dt = dt                     # Time horizon to predict (seconds)
        self.L = wheelbase               # Distance between front and rear axles (meters)
        self.max_steer = math.radians(max_steer_deg) # Max steering angle in radians
        self.max_accel = max_accel       # Maximum acceleration (m/s^2)
        self.max_decel = max_decel       # Maximum deceleration (m/s^2)

    def _map_actions_to_physics(self, pred_throttle, pred_steer):
        """
        Maps normalized neural network outputs to physical measurements.
        Assumes pred_throttle is [0, 1] (0 = full brake, 0.5 = coast, 1 = full throttle)
        Assumes pred_steer is [-1, 1] (-1 = full left, 1 = full right)
        """
        # 1. Map Throttle to Acceleration (m/s^2)
        if pred_throttle >= 0.5:
            # Scale 0.5 -> 1.0 to 0 -> max_accel
            accel = ((pred_throttle - 0.5) / 0.5) * self.max_accel
        else:
            # Scale 0.0 -> 0.5 to max_decel -> 0
            accel = ((0.5 - pred_throttle) / 0.5) * self.max_decel
            
        # 2. Map Steering to Radians
        delta = pred_steer * self.max_steer
        
        return accel, delta

    def estimate_ego_trajectory(self, v_0_kmh, pred_throttle, pred_steer):
        """
        Calculates the ego vehicle's travel distance and new speed over time dt.
        """
        # Convert initial speed to m/s
        v_0 = v_0_kmh / 3.6
        
        # Get physical acceleration and steering angle
        a, delta = self._map_actions_to_physics(pred_throttle, pred_steer)
        
        # 1. Update Speed: v = v0 + a*t
        v_future = max(0.0, v_0 + (a * self.dt)) # Prevent negative speed (going backwards)
        
        # 2. Calculate distance traveled along the path arc
        # If steering is non-zero, the car moves in an arc. 
        # Slip angle (beta) for low speeds in a kinematic model is approximately:
        # beta = arctan( 0.5 * tan(delta) )
        beta = math.atan(0.5 * math.tan(delta))
        
        # The rate of change of heading (yaw rate) is: theta_dot = (v / L) * cos(beta) * tan(delta)
        # For simple distance estimation (arc length), we can use basic kinematics:
        # s = v_0 * t + 0.5 * a * t^2
        dist_traveled_m = (v_0 * self.dt) + (0.5 * a * (self.dt ** 2))
        dist_traveled_m = max(0.0, dist_traveled_m) # Can't travel negative distance
        
        return v_future * 3.6, dist_traveled_m, a

    def estimate_lead_distance(self, current_vlm_dist, v_0_kmh, pred_throttle, pred_steer, lead_speed_kmh=None):
        """
        Calculates the estimated distance to the front vehicle after dt seconds.
        """
        if pd.isna(current_vlm_dist):
            return float('nan')

        # Calculate how far the ego vehicle moves
        future_speed_kmh, ego_dist_traveled, _ = self.estimate_ego_trajectory(v_0_kmh, pred_throttle, pred_steer)
        
        # Calculate how far the lead vehicle moves
        if lead_speed_kmh is None:
            # WORST CASE SAFETY ASSUMPTION: The lead vehicle slammed on its brakes and is stationary.
            lead_dist_traveled = 0.0
        else:
            # Assuming constant velocity for the lead vehicle over dt
            lead_dist_traveled = (lead_speed_kmh / 3.6) * self.dt
            
        # New Distance = Old Distance - Ego Movement + Lead Movement
        future_dist_m = current_vlm_dist - ego_dist_traveled + lead_dist_traveled
        
        # Distance cannot physically be less than 0 (0 means collision)
        return future_speed_kmh, max(0.0, future_dist_m)