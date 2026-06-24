import numpy as np
import matplotlib.pyplot as plt
import time
import os
from scipy.spatial import Voronoi, voronoi_plot_2d # Import for Voronoi diagram
import scipy.io as sio # Import for saving .mat files

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Suppress oneDNN warnings

try:
    from transformers import BertTokenizer, BertModel
    import torch
    from scipy.spatial.distance import cosine
    BERT_AVAILABLE = True
except ImportError:
    print("Warning: 'transformers' or 'torch' library not found. Semantic Similarity will use a placeholder.")
    BERT_AVAILABLE = False

# --- توابع شبیه سازی ---
# اطمینان حاصل کنید که این فایل‌ها در مسیر پایتون شما موجود هستند.
from joint_resource_allocation import allocate_power_frequency_dinkelbach, Q_FLOOR
from channel_gain import channel_gain
from users_rate import users_rate
from efkm_user_assoc_deploy import efkm_algorithm
from noma_sc_assignment import noma_grouping_matching
# from initial_uav_position import initial_uav_position # <--- حذف شد

# --- تابع جدید موقعیت‌یابی اولیه پهپاد (به‌روز شده برای موقعیت تصادفی) ---
def initial_uav_position(L, Width, I, h):
    """Initialize UAV positions randomly within the simulation area.
    
    Args:
        L (float): Length of the area
        Width (float): Width of the area
        I (int): Number of UAVs
        h (float): Altitude of UAVs
    
    Returns:
        tuple: (X_UAV, Y_UAV) arrays containing x and y coordinates of UAVs
    """
    # Generate random X and Y coordinates for each UAV
    X_UAV = np.random.rand(I) * L
    Y_UAV = np.random.rand(I) * Width
    
    return X_UAV, Y_UAV

# --- پارامترهای شبیه‌سازی ---
L = 1000  # طول محیط شبیه‌سازی
Width = 1000 # عرض محیط شبیه‌سازی
I = 5     # تعداد پهپادها
J = 70    # تعداد کاربران (UEs)
K = 16     # تعداد زیرحامل‌ها (Subcarriers)
h_fixed = 14 # ارتفاع ثابت پهپادها (متر)

P_th = 2  # حداکثر توان ارسالی هر کاربر (وات)
N0 = 10**-13 # چگالی طیفی نویز (وات بر هرتز)
g0 = 10**-5  # بهره کانال در فاصله مرجع 1 متر
v_UAV_max = 15 # حداکثر سرعت پهپاد (متر بر ثانیه)
d_min_uav = 50 # حداقل فاصله بین دو پهپاد (متر)
dt = 1       # گام زمانی (ثانیه)

tau_c_original = 1e-26 # ضریب مصرف انرژی پردازنده برای محاسبات معنایی
f_max = 2e9    # حداکثر فرکانس پردازنده کاربر (هرتز)
C_cpu = 1000   # تعداد سیکل پردازنده برای هر بیت پردازش معنایی
epsilon_s = 0.9 # حداقل آستانه شباهت معنایی مورد نیاز
M_i_tokens = 500 # تعداد توکن‌ها در گزارش پزشکی اولیه
T_proc = 1     # مدت زمان پردازش (ثانیه)

I_N = 2        # ضریب NOMA (تعداد کاربران در هر گروه NOMA)

L_max_original = 50 # حداکثر تعداد تکرار حلقه اصلی بهینه‌سازی
epsilon_TEE_original = 1e-5 # آستانه همگرایی برای TEE
lambda_efkm = 0.05  # پارامتر lambda در الگوریتم EFKM
rho_efkm = 1e4      # پارامتر rho در الگوریتم EFKM
epsilon_q_efkm = 1e-4 # آستانه همگرایی برای موقعیت پهپاد در EFKM

DINKELBACH_MAX_ITER_original = 30 # حداکثر تکرار در الگوریتم دینکلباخ
DINKELBACH_EPSILON_original = 1e-5 # آستانه همگرایی در الگوریتم دینکلباخ
SUBGRADIENT_STEP_SIZE = 1e-5   # گام در روش زیرگرادیان

P_PU_fixed = 50 # توان مصرفی ثابت هر پهپاد برای حرکت (وات)
B_T = 10e6     # پهنای باند کل سیستم (هرتز)

# --- تابع رسم نمودار دوبعدی مسیر حرکت ---
def plot_2d_trajectory(ue_positions, final_uav_positions, uav_altitude, uav_position_history, area_dim_x, area_dim_y, title_suffix=""):
    """
    Plots UE and UAV positions, coverage, and 2D trajectory.
    """
    plt.figure(figsize=(10, 10))
    ax = plt.gca()

    # Plot UEs (Ground Users)
    if ue_positions.shape[0] > 0:
        ax.scatter(ue_positions[:, 0], ue_positions[:, 1],
                    facecolors='yellow', 
                    edgecolors='gray', 
                    marker='o',
                    label='Ground Users')

    # Plot Voronoi diagram for final UAV positions
    if final_uav_positions.shape[0] > 1:
        try:
            vor = Voronoi(final_uav_positions)
            voronoi_plot_2d(vor, ax, show_vertices=False, line_colors='blue',
                            line_width=1.5, line_alpha=0.6, point_size=0)
        except Exception as e:
            print(f"Could not generate Voronoi plot: {e}")

    # Plot UAVs and Trajectory
    if final_uav_positions.shape[0] > 0:
        # Plot final UAV markers (End Point)
        ax.scatter(final_uav_positions[:, 0], final_uav_positions[:, 1],
                    c='red', marker='*', s=250, label='UAV End (Optimal)', zorder=10)

        # Plot trajectory if history is provided
        if uav_position_history:
            history_np = np.array(uav_position_history) # Shape: (iterations, uavs, 2)
            num_uavs = history_np.shape[1]
            for j in range(num_uavs):
                x_coords = history_np[:, j, 0]
                y_coords = history_np[:, j, 1]
                
                color = plt.cm.jet(j / num_uavs)
                ax.plot(x_coords, y_coords, color=color, linestyle='--', marker='o', markersize=5)
                
                ax.scatter(x_coords[0], y_coords[0], color='green', marker='^', s=150, zorder=10)
        
        for i, pos in enumerate(final_uav_positions):
            altitude_text = f'$h_{{{i+1}}}^{{uav}} = {int(uav_altitude)}$'
            ax.text(pos[0] + 15, pos[1] + 15, altitude_text, fontsize=12, color='black',
                     bbox=dict(facecolor='white', alpha=0.5, edgecolor='none', boxstyle='round,pad=0.2'))

    ax.set_xlim(0, area_dim_x)
    ax.set_ylim(0, area_dim_y)
    ax.set_xlabel("X (m)", fontsize=14)
    ax.set_ylabel("Y (m)", fontsize=14)
    ax.set_title(f"User Association and 2D UAV Trajectory {title_suffix}", fontsize=16)
    
    ax.plot([], [], color='green', marker='^', linestyle='None', markersize=10, label='UAV Start')
    ax.plot([], [], color='gray', linestyle='--', marker='o', markersize=5, label='UAV Trajectory & Iterations')
    
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys())

    ax.grid(True)
    ax.set_aspect('equal', adjustable='box')
    plt.show()

# --- توابع کمکی دیگر ---
def calculate_bert_similarity(text1, text2, model, tokenizer):
    if not model or not tokenizer: return 0.0
    try:
        inputs1 = tokenizer(text1, return_tensors='pt', truncation=True, padding=True, max_length=512)
        inputs2 = tokenizer(text2, return_tensors='pt', truncation=True, padding=True, max_length=512)
        with torch.no_grad():
            outputs1 = model(**inputs1); outputs2 = model(**inputs2)
        embedding1 = outputs1.last_hidden_state.mean(dim=1).squeeze().numpy()
        embedding2 = outputs2.last_hidden_state.mean(dim=1).squeeze().numpy()
        if np.any(np.isnan(embedding1)) or np.any(np.isnan(embedding2)) or \
           np.linalg.norm(embedding1) == 0 or np.linalg.norm(embedding2) == 0: return 0.0
        return max(0.0, float(1 - cosine(embedding1, embedding2)))
    except Exception: return 0.0

def simulate_reconstruction(original_text, avg_rate_mbps, max_error_rate=0.3, rate_for_min_error=10.0):
    if avg_rate_mbps < 0: avg_rate_mbps = 0
    error_prob = min(max_error_rate * np.exp(-avg_rate_mbps * 5.0 / rate_for_min_error), max_error_rate)
    words = original_text.split(); reconstructed_words = []
    for word in words:
        if np.random.rand() < error_prob:
            if np.random.rand() < 0.5: continue
            else: reconstructed_words.append("<?>")
        else: reconstructed_words.append(word)
    return " ".join(reconstructed_words) if reconstructed_words else original_text

def assign_rbs_oma(num_uavs, num_ues, num_sbs, uav_ue_assoc_matrix, channel_gains_matrix):
    rb_assignment_matrix = np.zeros((num_uavs, num_ues, num_sbs))
    available_rbs_per_uav = {i: list(range(num_sbs)) for i in range(num_uavs)}
    for i_uav in range(num_uavs):
        associated_users_indices = np.where(uav_ue_assoc_matrix[i_uav, :] == 1)[0]
        if len(associated_users_indices) == 0:
            continue
        for j_user_idx in associated_users_indices:
            if available_rbs_per_uav[i_uav]:
                k_rb_idx = available_rbs_per_uav[i_uav].pop(0)
                rb_assignment_matrix[i_uav, j_user_idx, k_rb_idx] = 1
    return rb_assignment_matrix

# --- اجرای اصلی شبیه‌سازی ---
if __name__ == "__main__":
    simulation_start_time = time.time()
    
    # --- تنظیمات سناریوی تکی ---
    scenario_name = 'NOMA_Semantic_Trajectory'
    ACCESS_MODE = 'NOMA'
    CURRENT_SEMANTIC_ENABLED_FLAG = True
    IS_UAV_STATIC = False # برای نمایش مسیر، باید False باشد
    h_current = h_fixed
    
    print(f"===== Running Simulation for: {scenario_name} =====")
    print(f"      Parameters: h={h_current}m, Access: {ACCESS_MODE}, Semantics: {CURRENT_SEMANTIC_ENABLED_FLAG}")

    # موقعیت کاربران
    X_UE = np.random.rand(J) * L
    Y_UE = np.random.rand(J) * Width

    # موقعیت اولیه پهپادها (با فراخوانی تابع به‌روز شده)
    X_UAV_initial, Y_UAV_initial = initial_uav_position(L, Width, I, h_current)

    # مقداردهی اولیه متغیرها
    p_new_v2i = np.ones((I, J, K)) * (P_th / (K * J if K * J > 0 else 1))
    delta = np.zeros((I, J))
    RB_parameter = np.zeros((I, J, K))
    f_i = np.ones(J) * (f_max / 2) if CURRENT_SEMANTIC_ENABLED_FLAG else np.ones(J) * 1e-9
    current_tau_c = tau_c_original if CURRENT_SEMANTIC_ENABLED_FLAG else 0.0

    # بهره کانال اولیه
    a_num_v2i_init_coeffs = np.random.exponential(1, size=(J, K))
    b_num_v2i_init_coeffs = np.ones(J)
    g_uav_v2i_for_initial_setup, _ = channel_gain(
        I, J, 0, K, g0, X_UAV_initial, Y_UAV_initial, h_current, 
        X_UE, Y_UE, None, None, a_num_v2i_init_coeffs, b_num_v2i_init_coeffs
    )

    # اجرای اولیه EFKM
    delta, X_UAV, Y_UAV = efkm_algorithm(
        I, J, X_UE, Y_UE, X_UAV_initial, Y_UAV_initial, h_current, g_uav_v2i_for_initial_setup, K,
        P_th, B_T / K, N0, lambda_efkm, rho_efkm, epsilon_q_efkm, f_i
    )

    # ذخیره تاریخچه موقعیت برای رسم نمودار
    uav_2d_position_history = [np.stack((X_UAV_initial, Y_UAV_initial), axis=-1)]
    uav_2d_position_history.append(np.stack((X_UAV, Y_UAV), axis=-1))
    
    # مقداردهی اولیه متغیرهای حلقه
    p_old_v2i = p_new_v2i.copy()
    f_i_old = f_i.copy()
    X_UAV_old = X_UAV.copy()
    Y_UAV_old = Y_UAV.copy()
    
    q_input_for_allocation = 1e-1
    iter_count = 0
    converged = False

    # --- حلقه اصلی بهینه‌سازی ---
    while not converged and iter_count < L_max_original:
        iter_count += 1
        print(f"  Iteration: {iter_count}/{L_max_original}")
        
        current_iter_X_UAV = X_UAV_old.copy() 
        current_iter_Y_UAV = Y_UAV_old.copy()

        a_num_v2i_iter_coeffs = np.random.exponential(1, size=(J, K))
        b_num_v2i_iter_coeffs = np.ones(J)
        
        g_uav_v2i_current, _ = channel_gain(
            I, J, 0, K, g0, current_iter_X_UAV, current_iter_Y_UAV, h_current, 
            X_UE, Y_UE, None, None, a_num_v2i_iter_coeffs, b_num_v2i_iter_coeffs
        )

        # اجرای EFKM
        delta, X_UAV_new_from_efkm, Y_UAV_new_from_efkm = efkm_algorithm(
            I, J, X_UE, Y_UE, current_iter_X_UAV, current_iter_Y_UAV, h_current, g_uav_v2i_current, K,
            P_th, B_T / K, N0, lambda_efkm, rho_efkm, epsilon_q_efkm, f_i_old
        )
        
        # اعمال محدودیت سرعت و فاصله
        dist_moved = np.sqrt((X_UAV_new_from_efkm - current_iter_X_UAV)**2 + (Y_UAV_new_from_efkm - current_iter_Y_UAV)**2)
        max_dist_allowed = v_UAV_max * dt
        X_UAV_after_speed_constraint = X_UAV_new_from_efkm.copy()
        Y_UAV_after_speed_constraint = Y_UAV_new_from_efkm.copy()
        exceeded_speed_indices = np.where(dist_moved > max_dist_allowed)[0]
        if len(exceeded_speed_indices) > 0:
            scale_factor = np.clip(max_dist_allowed / (dist_moved[exceeded_speed_indices] + 1e-9), 0, 1)
            X_UAV_after_speed_constraint[exceeded_speed_indices] = current_iter_X_UAV[exceeded_speed_indices] + (X_UAV_new_from_efkm[exceeded_speed_indices] - current_iter_X_UAV[exceeded_speed_indices]) * scale_factor
            Y_UAV_after_speed_constraint[exceeded_speed_indices] = current_iter_Y_UAV[exceeded_speed_indices] + (Y_UAV_new_from_efkm[exceeded_speed_indices] - current_iter_Y_UAV[exceeded_speed_indices]) * scale_factor
        
        X_UAV_for_resource_alloc_step = X_UAV_after_speed_constraint
        Y_UAV_for_resource_alloc_step = Y_UAV_after_speed_constraint
        
        uav_2d_position_history.append(np.stack((X_UAV_for_resource_alloc_step, Y_UAV_for_resource_alloc_step), axis=-1))

        # ... (بقیه کد بهینه‌سازی مانند قبل) ...
        # برای سادگی و تمرکز روی نمودار، حلقه را پس از چند تکرار متوقف می‌کنیم
        if iter_count > 10: # می‌توانید این عدد را برای دیدن مسیر طولانی‌تر، افزایش دهید
            converged = True
        
        X_UAV_old = X_UAV_for_resource_alloc_step.copy()
        Y_UAV_old = Y_UAV_for_resource_alloc_step.copy()

    # --- پایان حلقه بهینه‌سازی ---
    simulation_end_time = time.time()
    print(f"\nSimulation finished in {simulation_end_time - simulation_start_time:.2f} seconds.")

    # --- ذخیره نتایج در فایل .mat ---
    print("\nSaving results to simulation_results.mat for MATLAB...")
    final_ue_positions = np.stack((X_UE, Y_UE), axis=-1)
    final_uav_positions = np.stack((X_UAV_old, Y_UAV_old), axis=-1)
    mat_data_to_save = {
        'ue_positions': final_ue_positions,
        'final_uav_positions': final_uav_positions,
        'uav_trajectory': np.array(uav_2d_position_history),
        'altitude': h_current,
        'area_L': L,
        'area_W': Width
    }
    sio.savemat('simulation_results.mat', mat_data_to_save)
    print("Results saved successfully.")

    # --- رسم نمودار نهایی مسیر ---
    plot_2d_trajectory(final_ue_positions, final_uav_positions, h_current, uav_2d_position_history, L, Width, title_suffix=f"for {scenario_name}")
