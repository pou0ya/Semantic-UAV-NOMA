# joint_resource_allocation.py
import numpy as np
from users_rate import users_rate

EPSILON = 1e-9
Q_FLOOR = 1e-1

# --- Helper function to calculate SINR (بدون تغییر) ---
def calculate_sinr(I, J, K, N0, power_alloc, rb_alloc, g_uav_v2i, user_assoc, Bw):
    # ... (کد تابع بدون تغییر) ...
    sinr_matrix = np.zeros((I, J, K))
    effective_power = power_alloc * rb_alloc

    for i_uav in range(I):
        for j_user in range(J):
            if user_assoc[i_uav, j_user] == 1:
                for k_rb in range(K):
                    if rb_alloc[i_uav, j_user, k_rb] == 1:
                        signal_power = effective_power[i_uav, j_user, k_rb] * g_uav_v2i[i_uav, j_user, k_rb]

                        # Inter-cluster interference
                        inter_cluster_interference = 0
                        for i_prime_uav in range(I):
                            if i_prime_uav != i_uav:
                                interference_gain = g_uav_v2i[i_uav, :, k_rb]
                                power_interferers = effective_power[i_prime_uav, :, k_rb]
                                # Check which users are associated with the interfering UAV
                                associated_interferers_mask = user_assoc[i_prime_uav, :]
                                inter_cluster_interference += np.sum(power_interferers * interference_gain * associated_interferers_mask)

                        # NOMA interference
                        noma_interference = 0
                        noma_group_indices = [j_other for j_other in range(J) if rb_alloc[i_uav, j_other, k_rb] == 1 and j_other != j_user]
                        if noma_group_indices:
                            current_user_gain = g_uav_v2i[i_uav, j_user, k_rb]
                            for j_other_user in noma_group_indices:
                                other_user_gain = g_uav_v2i[i_uav, j_other_user, k_rb]
                                if other_user_gain < current_user_gain:
                                     # Gain of the interfering signal at the receiver (UAV i_uav)
                                     interfering_signal_gain = g_uav_v2i[i_uav, j_other_user, k_rb]
                                     noma_interference += effective_power[i_uav, j_other_user, k_rb] * interfering_signal_gain


                        total_interference_plus_noise = inter_cluster_interference + noma_interference + N0

                        if total_interference_plus_noise > EPSILON:
                            sinr = signal_power / total_interference_plus_noise
                            sinr_matrix[i_uav, j_user, k_rb] = max(0, sinr)
                        elif signal_power > EPSILON:
                             sinr_matrix[i_uav, j_user, k_rb] = signal_power / EPSILON
                        # else sinr is 0
    return sinr_matrix


# --- تابع اصلی تخصیص منابع با روش Dinkelbach ---
# **** تغییر ۷: اضافه کردن پارامتر semantic_enabled ****
def allocate_power_frequency_dinkelbach(
    I, J, K, P_th, f_max, tau_c, T_proc, C_cpu, M_i_tokens, delta, RB_parameter,
    g_uav_v2i, N0, Bw, I_N, p_old_v2i, f_i_old, q_initial_estimate,
    dinkelbach_max_iter=50, dinkelbach_epsilon=1e-5,
    subgradient_step_size=0.01,
    P_PU_total = 0.0,
    semantic_enabled=True # **** پارامتر جدید ****
):
    """
    تخصیص مشترک توان و فرکانس CPU با استفاده از روش Dinkelbach و SCA
    """
    p_current = p_old_v2i.copy()
    f_current = f_i_old.copy()
    q_current = q_initial_estimate

    f_current = np.clip(f_current, 0, f_max)
    mu = np.random.rand(J) * 0.01 + EPSILON

    #print(f"    Running Dinkelbach (Semantics: {semantic_enabled}) for max {dinkelbach_max_iter} iterations...")

    for dinkelbach_iter in range(dinkelbach_max_iter):
        q_last_iter = q_current

        # --- 1. محاسبه پارامتر SCA (بتا) ---
        sinr_prev = calculate_sinr(I, J, K, N0, p_current, RB_parameter, g_uav_v2i, delta, Bw)
        beta_sca = sinr_prev / (1 + sinr_prev + EPSILON)
        beta_sca = np.maximum(beta_sca, 1e-5) * RB_parameter

        # --- 2. محاسبه شرطی بازده معنایی (اتا) ---
        # **** تغییر ۸: محاسبه شرطی eta_i_prev ****
        if semantic_enabled:
            f_safe_prev = np.maximum(f_current, EPSILON)
            Z_i_tokens_prev = (f_safe_prev * T_proc) / C_cpu
            eta_i_prev = Z_i_tokens_prev / M_i_tokens
            eta_i_prev = np.clip(eta_i_prev, 0.01, 1.0) # eta_min = 0.01
        else:
            eta_i_prev = np.ones(J) # بازده 1 است

        # --- 3. محاسبه توان بهینه p_new (Eq. 24) ---
        # tau_c ورودی اگر semantic_enabled=False باشد صفر است
        # eta_i_prev اگر semantic_enabled=False باشد 1 است
        mu_reshaped = mu[np.newaxis, :, np.newaxis]
        eta_i_reshaped = eta_i_prev[np.newaxis, :, np.newaxis]

        power_denominator = q_current * eta_i_reshaped + mu_reshaped
        power_denominator_safe = np.maximum(power_denominator, EPSILON)

        log2_e = 1.0 / np.log(2)
        power_numerator = Bw * beta_sca * log2_e

        p_candidate = power_numerator / power_denominator_safe
        p_new = np.maximum(0, p_candidate) * RB_parameter

        # --- 4. محاسبه فرکانس بهینه f_new (Eq. 25) ---
        # اگر tau_c = 0 باشد، f_new بهینه از نظر ریاضی بی‌نهایت می‌شود (چون P_semantic هزینه ندارد)
        # اما محدودیت f_max اعمال می‌شود.
        # اگر semantic_enabled=False، باید f_new را صفر یا مقدار خیلی کم در نظر بگیریم
        # تا با فرض عدم وجود پردازش معنایی سازگار باشد.
        # **** تغییر ۹: محاسبه شرطی f_new ****
        if semantic_enabled and tau_c > 1e-30: # فقط اگر معنایی فعال است و هزینه دارد
             # محاسبه P_i^tx با استفاده از p_new و eta_i_prev (محاسبه شده در بالا)
             # Ensure power is summed only over allocated RBs
             P_transmit_estimated_per_rb = p_new * RB_parameter
             P_transmit_estimated = eta_i_prev * np.sum(P_transmit_estimated_per_rb, axis=(0, 2)) # Shape: (J,)


             if not np.all(np.isfinite(P_transmit_estimated)):
                  print(f"        WARNING: P_transmit_estimated contains NaN/Inf!")
                  P_transmit_estimated = np.nan_to_num(P_transmit_estimated, nan=P_th, posinf=P_th, neginf=0.0)

             numerator = P_th - P_transmit_estimated
             # f_arg = numerator / tau_c # Original
             # Handle potential division by zero for tau_c
             if abs(tau_c) > 1e-30:
                 f_arg = numerator.astype(np.float64) / np.float64(tau_c)
             else:
                 f_arg = np.zeros_like(numerator) # Avoid division by zero


             f_arg_safe = np.maximum(0, f_arg)

             try:
                 f_new_raw = np.power(f_arg_safe.astype(np.float64), 1/3)
             except FloatingPointError:
                  print(f"        WARNING: FloatingPointError during f_new_raw calculation. Setting to zero.")
                  # Identify problematic values
                  problematic_indices = np.where(~np.isfinite(f_arg_safe) | (f_arg_safe < 0))[0]
                  # Recompute safely, setting problematic to 0
                  f_arg_safe_corrected = f_arg_safe.copy()
                  f_arg_safe_corrected[problematic_indices] = 0
                  # Try power again
                  try:
                      f_new_raw = np.power(f_arg_safe_corrected.astype(np.float64), 1/3)
                      f_new_raw[problematic_indices] = 0 # Ensure problematic results are zero
                  except Exception as e_inner:
                      print(f"          ERROR: Could not compute power even after correction: {e_inner}")
                      f_new_raw = np.zeros_like(f_arg_safe) # Fallback to zero

             f_new = np.minimum(f_new_raw, f_max)
             f_new = np.maximum(f_new, 0)
             f_new = np.nan_to_num(f_new, nan=0.0) # Handle any remaining NaNs

        else:
             # اگر معنایی غیرفعال است یا tau_c=0، فرکانس بهینه صفر است
             f_new = np.zeros(J)

        # --- 5. به‌روزرسانی ضریب لاگرانژ mu ---
        # **** تغییر ۱۰: محاسبه شرطی eta_i_new ****
        if semantic_enabled:
            f_safe_new = np.maximum(f_new, EPSILON)
            Z_i_tokens_new = (f_safe_new * T_proc) / C_cpu
            eta_i_new = Z_i_tokens_new / M_i_tokens
            eta_i_new = np.clip(eta_i_new, 0.01, 1.0)
        else:
            eta_i_new = np.ones(J)

        # P_semantic_new صفر خواهد بود اگر tau_c=0
        P_semantic_new = tau_c * f_new**3
        # P_transmit_new_total از eta_i_new استفاده می‌کند که اگر semantic_enabled=False برابر 1 است
        P_transmit_new_total = eta_i_new * np.sum(p_new * RB_parameter, axis=(0, 2))
        P_total_user = P_semantic_new + P_transmit_new_total
        constraint_slack = P_total_user - P_th

        mu = np.maximum(0, mu + subgradient_step_size * constraint_slack)

        p_current = p_new.copy()
        f_current = f_new.copy() # f_current اگر semantic_enabled=False صفر خواهد بود

        # --- 6. محاسبه TEE جدید (q_new) برای بررسی همگرایی ---
        rate_matrix_new = users_rate(I, J, K, N0, I_N, p_current, RB_parameter, g_uav_v2i, delta, Bw)
        R_T_new = np.sum(rate_matrix_new)

        # توان کل مصرفی کاربران (P_semantic_new اگر tau_c=0 صفر است)
        P_total_users_consumption = np.sum(P_total_user)
        # توان کل شبکه شامل پهپادها
        P_total_consumption = P_total_users_consumption + P_PU_total

        # محاسبه q بر اساس توان کل شبکه
        if P_total_consumption > EPSILON:
            q_new = R_T_new / P_total_consumption
        else:
            q_new = 0

        if dinkelbach_iter % 10 == 0 or dinkelbach_iter == dinkelbach_max_iter - 1:
            user_idx_log = 0
            if J > user_idx_log:
                # Ensure indices are valid before accessing
                 log_f = f_current[user_idx_log] if len(f_current) > user_idx_log else -1
                 log_mu = mu[user_idx_log] if len(mu) > user_idx_log else -1
                 log_slack = constraint_slack[user_idx_log] if len(constraint_slack) > user_idx_log else -1
                 log_p_sum = np.sum(p_current[:, user_idx_log, :] * RB_parameter[:, user_idx_log, :]) if p_current.shape[1] > user_idx_log else -1
                 #print(f"    Dinkelbach Iter {dinkelbach_iter}: q={q_new:.4e} (R_T={R_T_new:.3e}, P_tot={P_total_consumption:.3e}) | mu[{user_idx_log}]={log_mu:.2e} | slack[{user_idx_log}]={log_slack:.2e} | f[{user_idx_log}]={log_f:.2e} | p_sum[{user_idx_log}]={log_p_sum:.2e}")

        delta_q_rel = abs(q_new - q_last_iter) / (abs(q_last_iter) + EPSILON) # Use abs() for denominator
        if delta_q_rel < dinkelbach_epsilon and dinkelbach_iter > 0:
            #print(f"    Dinkelbach converged in {dinkelbach_iter + 1} iterations (q change: {delta_q_rel:.2e}). Final q={q_new:.4e}")
            q_current = q_new
            break

        q_current = q_new

    #if dinkelbach_iter == dinkelbach_max_iter - 1:
        #print(f"    Dinkelbach reached max iterations ({dinkelbach_max_iter}). Final q={q_current:.4e}")

    # --- مقیاس‌دهی نهایی برای تضمین محدودیت C1 ---
    p_final = p_current
    f_final = f_current # اگر معنایی غیرفعال باشد، این صفر است

    # **** تغییر ۱۱: محاسبه شرطی eta_i_final ****
    if semantic_enabled:
        f_safe_final = np.maximum(f_final, EPSILON)
        Z_i_tokens_final = (f_safe_final * T_proc) / C_cpu
        eta_i_final = Z_i_tokens_final / M_i_tokens
        eta_i_final = np.clip(eta_i_final, 0.01, 1.0)
    else:
        eta_i_final = np.ones(J)

    # P_semantic_final اگر tau_c=0 صفر است
    P_semantic_final = tau_c * f_final**3
    # P_transmit_final از eta_i_final استفاده می‌کند
    P_transmit_final = eta_i_final * np.sum(p_final * RB_parameter, axis=(0, 2))
    P_total_final_user = P_semantic_final + P_transmit_final

    # مقیاس دهی فقط در صورت نقض محدودیت
    scale_down_indices = np.where(P_total_final_user > P_th + EPSILON)[0]
    if len(scale_down_indices) > 0:
        num_scaled = len(scale_down_indices)
        print(f"    Final power scaling needed for {num_scaled} users ({num_scaled/J*100:.1f}%). Max violation: {np.max(P_total_final_user[scale_down_indices] - P_th):.2e}")

        scale_factor = P_th / (P_total_final_user[scale_down_indices] + EPSILON)
        scale_factor = np.clip(scale_factor, 0, 1)

        for i, user_idx in enumerate(scale_down_indices):
             # اگر tau_c > 0 باشد و معنایی فعال باشد، فرکانس را مقیاس بده
             if semantic_enabled and tau_c > 1e-30:
                  current_f_cubed = f_final[user_idx]**3
                  # Only scale if f > 0 and scale_factor is valid
                  if current_f_cubed > 0 and 0 <= scale_factor[i] <= 1:
                     f_final[user_idx] = np.power(current_f_cubed * scale_factor[i], 1/3)
                  else:
                      f_final[user_idx] = 0 # Set to zero if scaling is problematic

             # توان ارسال همیشه مقیاس داده می‌شود
             p_final[:, user_idx, :] *= scale_factor[i]

        p_final[RB_parameter == 0] = 0
        p_final = np.maximum(0, p_final)
        f_final = np.maximum(0, f_final) # Ensure frequency is non-negative


    return p_final, f_final