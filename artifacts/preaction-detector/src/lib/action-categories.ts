export const ACTION_CATEGORIES = {
  "Locomotion & Movement": [
    "start_walking", "start_running", "start_jogging", "stop_moving", 
    "turn_left", "turn_right", "turn_around", "change_direction", 
    "step_forward", "step_backward", "sidestep", "climb_stairs", 
    "descend_stairs", "start_crawling", "start_sprinting"
  ],
  "Posture Changes": [
    "stand_up", "sit_down", "lie_down", "get_up_from_lying", 
    "crouch_down", "kneel_down", "rise_from_kneeling", "bend_forward", 
    "lean_back", "lean_sideways", "arch_back", "slouch"
  ],
  "Upper Body Actions": [
    "raise_left_hand", "raise_right_hand", "lower_hand", "wave_hand", 
    "point_at_object", "clap_hands", "cross_arms", "uncross_arms", 
    "fold_arms", "stretch_arms", "reach_forward", "reach_upward", 
    "reach_sideways", "grab_object", "release_object", "throw_object", 
    "catch_object", "push_object", "pull_object", "lift_object"
  ],
  "Hand & Finger Actions": [
    "make_fist", "open_hand", "point_index_finger", "thumbs_up_down", 
    "pinch_gesture", "snap_fingers", "rub_hands", "interlock_fingers", 
    "touch_face", "touch_head_hair", "cover_mouth", "scratch", 
    "adjust_glasses", "hold_phone", "type_swipe"
  ],
  "Lower Body Actions": [
    "kick", "stamp_foot", "tap_foot", "shift_weight", "lift_knee", 
    "extend_leg", "cross_legs", "uncross_legs", "squat", "lunge"
  ],
  "Head & Facial Actions": [
    "turn_head_left", "turn_head_right", "look_up", "look_down", 
    "nod_head", "shake_head", "tilt_head", "look_at_person", 
    "look_at_object", "blink_rapidly", "raise_eyebrows", "open_mouth"
  ],
  "Social & Interaction Actions": [
    "initiate_handshake", "hug", "high_five", "wave_goodbye", 
    "approach_person", "back_away", "start_talking", "listen_focus", 
    "avoid_collision", "follow_person"
  ],
  "Sports & Exercise Actions": [
    "jump", "hop", "skip", "swing_arm", "prepare_to_hit", 
    "kick_ball", "throw_ball", "catch_ball"
  ],
  "Daily Activities": [
    "open_door", "close_door", "pick_up_item", "put_down_item", 
    "open_drawer", "close_drawer", "sit_on_chair", "get_off_chair", 
    "drink_from_cup", "eat_food"
  ],
  "Emergency & Safety Actions": [
    "fall_detection", "brace_for_impact", "duck_cover", "run_away", 
    "shield_face", "reach_for_support"
  ]
};

export const ALL_ACTIONS = Object.entries(ACTION_CATEGORIES).flatMap(([category, actions]) => 
  actions.map(name => ({ category, name }))
);
