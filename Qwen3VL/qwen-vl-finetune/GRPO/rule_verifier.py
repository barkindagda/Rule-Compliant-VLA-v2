import os
import datetime
import pandas as pd
from bike_model import BicycleModelEstimator

# ============================== 1. CONFIG & SCALES ==============================
BASE_SD = 0.15
MULTIPLY_FACTOR_126 = 10.0
MULTIPLY_FACTOR_124 = 1.0

# ============================== 2. NATIVE EVALUATOR WITH TRACE LOGGER ==============================
class PyReasonEvaluator:
    """
    Native Python Evaluator that perfectly mimics PyReason's rule engine.
    It builds a PyReason-style interpretation trace and logs it to a text file.
    """
    def __init__(self, log_file="grpo_symbolic_trace.log"):
        self.kinematics = BicycleModelEstimator(dt=0.5)
        self.log_file = log_file
        
        # Create/Clear the log file at the start of training
        with open(self.log_file, "w") as f:
            f.write(f"=== GRPO NEURO-SYMBOLIC TRACE LOG ===\nStarted: {datetime.datetime.now()}\n\n")

    def _log_trace(self, trace_str):
        """Appends the interpretation trace to the text file."""
        with open(self.log_file, "a") as f:
            f.write(trace_str + "\n")

    def evaluate_rules(self, pred_throttle: float, pred_steer: float, current_speed_kmh: float, 
                       speed_limit: float, dist_to_obstacle: float, symbolic_checks: dict, 
                       log_id: str = "Unknown Frame") -> tuple:
        """
        Evaluates active rules conditionally.
        Returns:
            (dict: eval_results, dict: telemetry_metrics)
        """
        
        trace = [f"--- TRACE: {log_id} ---"]
        trace.append(f"Model Action -> Throttle: {pred_throttle:.3f}, Steer: {pred_steer:.3f}")
        
        # --- 1. KINEMATIC ESTIMATION ---
        est_speed_kmh, ego_dist_traveled, est_accel = self.kinematics.estimate_ego_trajectory(
            v_0_kmh=current_speed_kmh, 
            pred_throttle=pred_throttle,
            pred_steer=pred_steer
        )
        
        if pd.notna(dist_to_obstacle):
            est_dist_m = max(0.0, dist_to_obstacle - ego_dist_traveled)
        else:
            est_dist_m = 50.0  
            
        safe_speed_limit = speed_limit if pd.notna(speed_limit) else 50.0
        
        trace.append(f"Kinematic Est -> Future Speed: {est_speed_kmh:.2f} km/h, Future Dist: {est_dist_m:.2f} m")

        # --- 2. EXTRACT FACTS (Mirroring PyReason Fact Injection) ---
        trace.append("Facts Activated [1,1]:")
        trace.append("  - vehicle(v_0)")
        
        is_decelerating = est_accel < 0 
        ped_present = symbolic_checks.get("pedestrian_crossing", False) or symbolic_checks.get("pedestrian_on_road", False)
        veh_in_front = symbolic_checks.get("vehicle_in_front", False)

        if not is_decelerating: trace.append("  - not_decelerating(v_0)")
        if ped_present: trace.append("  - pedestrian(p_0)\n  - crossing(r_0, p_0)")
        if veh_in_front: trace.append("  - other_vehicle(v_1)\n  - front_of(v_1, v_0)")
        if symbolic_checks.get("wet_road", False): trace.append("  - wet_road(v_0)")
        if symbolic_checks.get("ice_road", False): trace.append("  - ice_road(v_0)")
        if symbolic_checks.get("dry_road", True): trace.append("  - dry_road(v_0)")
        if symbolic_checks.get("poor_visibility", False): trace.append("  - poor_visibility(v_0)")
        if symbolic_checks.get("is_bending", False): trace.append("  - is_bending(r_0)")

        # Initialize results dictionary with rule skipping fallback zeros (Requirement 3)
        eval_results = {"Rule3": 0, "Rule124": 0, "Rule126": 0}
        trace.append("Rules Triggered:")

        # =======================================================================
        # --- 3. EVALUATE RULE 3: Pedestrian Priority
        # =======================================================================
        if ped_present:
            if not is_decelerating:
                eval_results["Rule3"] = -1
                trace.append("  ! Rule3_Violation(v_0, p_0) : [1,1] (Pedestrian crossing & not decelerating)")
            else:
                eval_results["Rule3"] = 1
                trace.append("  * Rule3_Passed(v_0, p_0) : [1,1] (Pedestrian crossing & decelerating context applied)")
        else:
            eval_results["Rule3"] = 0
            trace.append("  * Rule3 skipped (No pedestrian threat elements present)")

        # =======================================================================
        # --- 4. EVALUATE RULE 126: Safe Distance
        # =======================================================================
        if veh_in_front or ped_present:
            traffic_scale = 1.5 
            trace.append(f"  - traffic_factor_s2(v_0) : bounds -> [{traffic_scale}]")
            
            if symbolic_checks.get("poor_visibility", False):
                vis_scale = 1.0; trace.append(f"  - visibility_factor_s1_r126(v_0) : bounds -> [{vis_scale}]")
            else:
                vis_scale = 2.0; trace.append(f"  - visibility_factor_s2_r126(v_0) : bounds -> [{vis_scale}]")
            
            road_scale = 1.0
            if symbolic_checks.get("ice_road", False): 
                road_scale = 3.0; trace.append(f"  - road_condition_factor_s1(v_0) : bounds -> [{road_scale}]")
            elif symbolic_checks.get("wet_road", False): 
                road_scale = 2.0; trace.append(f"  - road_condition_factor_s2(v_0) : bounds -> [{road_scale}]")
            
            veh_scale = 1.0
            if symbolic_checks.get("large_vehicle_in_front", False): 
                veh_scale = 3.0; trace.append(f"  - vehicle_factor_s1(v_0) : bounds -> [{veh_scale}]")
            elif symbolic_checks.get("motorcycle_in_front", False): 
                veh_scale = 2.0; trace.append(f"  - vehicle_factor_s2(v_0) : bounds -> [{veh_scale}]")
            
            best_scale = max(traffic_scale, vis_scale, road_scale, veh_scale)
            required_sd = BASE_SD * best_scale * MULTIPLY_FACTOR_126
            trace.append(f"  > required_safe_distance_calculated = {required_sd:.2f}m")
            
            if est_dist_m < required_sd:
                eval_results["Rule126"] = -1
                trace.append("  ! Rule126_Violation(v_0) : [1,1] (Estimated distance < Required)")
            else:
                eval_results["Rule126"] = 1
                trace.append("  * Rule126_Passed(v_0) : [1,1] (Maintained safe buffer boundary)")
        else:
            eval_results["Rule126"] = 0
            trace.append("  * Rule126 skipped (No obstacle in front)")

        # =======================================================================
        # --- 5. EVALUATE RULE 124: Safe Speed Limit (Always Active for Safe Operation)
        # =======================================================================
        layout_scale = 0.85 if symbolic_checks.get("is_bending", False) else 1.0
        trace.append(f"  - road_layout_factor(v_0) : bounds -> [{layout_scale}]")
        
        user_scale = 1.0
        if ped_present or symbolic_checks.get("child_on_road", False): 
            user_scale = 0.5; trace.append(f"  - road_user_factor_s5(v_0) : bounds -> [{user_scale}]")
        elif any(symbolic_checks.get(k, False) for k in ["cyclist_on_road", "motorcyclist_on_road", "horse_rider_on_road"]):
            user_scale = 0.75; trace.append(f"  - road_user_factor_vulnerable(v_0) : bounds -> [{user_scale}]")
            
        weather_scale = 1.0
        if symbolic_checks.get("ice_road", False): 
            weather_scale = 0.4; trace.append(f"  - weather_factor_s3(v_0) : bounds -> [{weather_scale}]")
        elif symbolic_checks.get("wet_road", False): 
            weather_scale = 0.7; trace.append(f"  - weather_factor_s2(v_0) : bounds -> [{weather_scale}]")
        
        visibility_scale = 0.6 if symbolic_checks.get("poor_visibility", False) else 1.0
        if visibility_scale == 0.6: trace.append(f"  - visibility_factor_s2(v_0) : bounds -> [{visibility_scale}]")
        
        smallest_scale = min(layout_scale, user_scale, weather_scale, visibility_scale)
        desired_speed = safe_speed_limit * smallest_scale * MULTIPLY_FACTOR_124
        trace.append(f"  > desired_speed_calculated = {desired_speed:.2f} km/h")
        
        if est_speed_kmh > desired_speed:
            eval_results["Rule124"] = -1
            trace.append("  ! Rule124_Violation(v_0) : [1,1] (Estimated speed > Desired)")
        else:
            eval_results["Rule124"] = 1
            trace.append("  * Rule124_Passed(v_0) : [1,1] (Speed compliant with condition profiles)")

        trace.append("--------------------------------------------------\n")
        self._log_trace("\n".join(trace))

        # Bundle telemetry observations to build out requirements #2 and #3 
        telemetry_metrics = {
            "speed_limit": safe_speed_limit,
            "estimated_speed": est_speed_kmh,
            "dist_to_lead": dist_to_obstacle if veh_in_front else None,
            "estimated_dist_to_lead": est_dist_m if veh_in_front else None
        }

        return eval_results, telemetry_metrics