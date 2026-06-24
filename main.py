import numpy as np
import matplotlib.pyplot as plt
import time
import os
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
# فرض بر این است که این فایل‌ها در مسیر پایتون شما موجود هستند.
# اطمینان حاصل کنید که نام فایل‌ها و توابع داخلی آنها با کد شما مطابقت دارد.
from joint_resource_allocation import allocate_power_frequency_dinkelbach, Q_FLOOR
from channel_gain import channel_gain
from users_rate import users_rate
from efkm_user_assoc_deploy import efkm_algorithm
from noma_sc_assignment import noma_grouping_matching
from initial_uav_position import initial_uav_position

# --- پارامترهای شبیه‌سازی (مطابق ورودی شما) ---
L = 1000  # طول محیط شبیه‌سازی
Width = 100 # عرض محیط شبیه‌سازی
I = 5     # تعداد پهپادها
J = 70    # تعداد کاربران (UEs)
K = 16     # تعداد زیرحامل‌ها (Subcarriers)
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
SUBGRADIENT_STEP_SIZE = 1e-5   # گام در روش زیرگرادیان (اگر استفاده شود)

m_U = 2.0      # جرم پهپاد (کیلوگرم) - برای محاسبه توان مصرفی حرکتی اگر فرمول دقیق استفاده شود
P_PU_fixed = 50 # توان مصرفی ثابت هر پهپاد برای حرکت (وات) - اگر متحرک باشد
P_hover_static_per_uav = 100 # توان مصرفی هر پهپاد استاتیک برای شناوری/عملیات پایه (وات) - پارامتر جدید

B_T = 10e6     # پهنای باند کل سیستم (هرتز)

# --- آماده‌سازی BERT (یکبار) ---
bert_model = None
bert_tokenizer = None
original_medical_reports = []
if BERT_AVAILABLE:
    print("Loading BERT model and tokenizer (once)...")
    try:
        model_name = 'huawei-noah/TinyBERT_General_4L_312D' # یا مدل BERT دیگری که در دسترس دارید
        bert_tokenizer = BertTokenizer.from_pretrained(model_name)
        bert_model = BertModel.from_pretrained(model_name)
        bert_model.eval()
        print("BERT model loaded successfully.")
        report_templates = [
            "Patient shows symptoms of arrhythmia with occasional palpitations. Heart rate variability decreased.",
            "Oxygen saturation levels dropped to 88% during sleep study. Recommend further investigation for sleep apnea.",
            "Blood pressure readings consistently high, averaging 150/95 mmHg. Consider medication adjustment.",
            "ECG indicates minor ST depression in leads V2-V4. Stable angina suspected.",
            "Glucose levels fluctuating significantly post-meal. Insulin dosage requires review."
        ] * (J // 5 + 1) # J تعداد کاربران است
        for i_report in range(J):
             original_medical_reports.append(report_templates[i_report % len(report_templates)] + f" Patient ID: {1000+i_report}")
        print(f"Generated {len(original_medical_reports)} sample medical reports.")
    except Exception as e:
        print(f"Error loading BERT model: {e}. Semantic Similarity will use a placeholder.")
        BERT_AVAILABLE = False

# --- توابع کمکی (بدون تغییر، از کد شما) ---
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
            else: reconstructed_words.append("<?>") # جایگزینی کلمه با توکن خطا
        else: reconstructed_words.append(word)
    return " ".join(reconstructed_words) if reconstructed_words else original_text

def assign_rbs_oma(num_uavs, num_ues, num_sbs, uav_ue_assoc_matrix, channel_gains_matrix):
    # تخصیص بلوک‌های منابع (RB) برای حالت OMA
    # uav_ue_assoc_matrix (delta): ماتریس I x J که نشان می‌دهد کدام کاربر به کدام پهپاد متصل است
    # channel_gains_matrix: ماتریس بهره کانال برای استفاده احتمالی در اولویت‌بندی (اینجا ساده‌سازی شده)
    rb_assignment_matrix = np.zeros((num_uavs, num_ues, num_sbs))
    available_rbs_per_uav = {i: list(range(num_sbs)) for i in range(num_uavs)}

    for i_uav in range(num_uavs):
        associated_users_indices = np.where(uav_ue_assoc_matrix[i_uav, :] == 1)[0]
        if len(associated_users_indices) == 0:
            continue
        
        # اینجا می‌توان یک منطق اولویت‌بندی بر اساس بهره کانال اضافه کرد
        # برای سادگی، به ترتیب تخصیص می‌دهیم
        for j_user_idx in associated_users_indices:
            if available_rbs_per_uav[i_uav]:
                k_rb_idx = available_rbs_per_uav[i_uav].pop(0) # اولین RB در دسترس را بردار
                rb_assignment_matrix[i_uav, j_user_idx, k_rb_idx] = 1
            # else: # اگر RB کم بیاید، به این کاربر RB نمی‌رسد (در این پیاده‌سازی ساده)
    return rb_assignment_matrix

# --- تعریف سناریوهای شبیه‌سازی ---
scenarios = [
    {'name': 'NOMA_Semantic', 'access_mode': 'NOMA', 'semantic_enabled': True, 'uav_static': False, 'color': 'blue', 'marker': 'o-'},
    {'name': 'NOMA_NoSemantic', 'access_mode': 'NOMA', 'semantic_enabled': False, 'uav_static': False, 'color': 'green', 'marker': 's-'},
    {'name': 'OMA_Semantic', 'access_mode': 'OMA', 'semantic_enabled': True, 'uav_static': False, 'color': 'red', 'marker': '^-'},
    {'name': 'OMA_NoSemantic', 'access_mode': 'OMA', 'semantic_enabled': False, 'uav_static': False, 'color': 'purple', 'marker': 'd-'},
    # سناریوهای جدید استاتیک
    {'name': 'OMA_Static_Semantic', 'access_mode': 'OMA', 'semantic_enabled': True, 'uav_static': True, 'color': 'cyan', 'marker': 'x-'},
    {'name': 'NOMA_Static_Semantic', 'access_mode': 'NOMA', 'semantic_enabled': True, 'uav_static': True, 'color': 'magenta', 'marker': 'P-'},
]

# --- تعریف محدوده ارتفاع برای سنجش ---
h_sweep_values = [20, 40, 60, 80, 100, 120]
# h_sweep_values = [60] # برای تست سریع‌تر

# کاهش پارامترهای همگرایی برای سرعت بخشیدن به sweep ارتفاع
L_max_sweep = 30
epsilon_TEE_sweep = 1e-4
DINKELBACH_MAX_ITER_sweep = 20
DINKELBACH_EPSILON_sweep = 1e-4

# ساختارهای داده برای ذخیره نتایج
all_tee_iterations_history_ref_h = {scenario['name']: [] for scenario in scenarios}
all_ss_iterations_history_ref_h = {scenario['name']: [] for scenario in scenarios}
final_tee_vs_h_results = {scenario['name']: [] for scenario in scenarios}

num_runs_per_config = 30 # تعداد اجرا برای هر نقطه (سناریو، ارتفاع) برای усреднение

# موقعیت یابی ثابت کاربران برای تمام شبیه‌سازی‌ها
X_UE_static = np.random.rand(J) * L
Y_UE_static = np.random.rand(J) * Width

simulation_start_total_time = time.time()

# --- حلقه بیرونی برای تغییر ارتفاع h ---
for h_current in h_sweep_values:
    print(f"\n<<<<< Running Simulation for UAV Altitude h = {h_current} m >>>>>")
    current_Bw = B_T / K # پهنای باند هر زیرحامل
    
    for scenario_config in scenarios:
        scenario_name = scenario_config['name']
        ACCESS_MODE = scenario_config['access_mode']
        CURRENT_SEMANTIC_ENABLED_FLAG = scenario_config['semantic_enabled']
        IS_UAV_STATIC = scenario_config.get('uav_static', False)

        print(f"\n===== Scenario: {scenario_name} (h={h_current}m, Access: {ACCESS_MODE}, Semantics: {CURRENT_SEMANTIC_ENABLED_FLAG}, Static UAV: {IS_UAV_STATIC}) =====")

        current_tau_c = tau_c_original
        if not CURRENT_SEMANTIC_ENABLED_FLAG:
            current_tau_c = 0.0 # بدون پردازش معنایی، مصرف انرژی پردازنده صفر
            f_i_initial_scenario = np.ones(J) * 1e-9 # فرکانس پردازنده نزدیک به صفر
        else:
            f_i_initial_scenario = np.ones(J) * (f_max / 2) # فرکانس پردازنده اولیه
        f_i_initial_scenario = np.clip(f_i_initial_scenario, 0, f_max)

        # تعیین توان مصرفی پهپادها برای سناریوی فعلی
        if IS_UAV_STATIC:
            current_P_PU_total_scenario_val = I * P_hover_static_per_uav # توان شناوری برای پهپادهای استاتیک
        else:
            current_P_PU_total_scenario_val = I * P_PU_fixed # توان حرکتی برای پهپادهای متحرک
        
        print(f"      UAV Propulsion/Hover Power for this scenario: {current_P_PU_total_scenario_val:.2f} W")


        tee_values_for_current_run_set = []

        for run in range(num_runs_per_config):
            # print(f"--- Scenario: {scenario_name}, h={h_current}m, Run: {run + 1}/{num_runs_per_config} ---")
            
            # موقعیت اولیه کاربران (ثابت در طول تمام اجراها و سناریوها)
            X_UE = X_UE_static 
            Y_UE = Y_UE_static

            # موقعیت اولیه پهپادها برای این اجرا
            X_UAV_run_initial, Y_UAV_run_initial = initial_uav_position(L, I, h_current)
            
            # مقداردهی اولیه متغیرها برای این اجرا
            p_new_v2i = np.ones((I, J, K)) * (P_th / (K * J if K * J > 0 else 1)) # توان اولیه تخصیص یافته
            delta = np.zeros((I, J)) # ماتریس تخصیص کاربر به پهپاد
            RB_parameter = np.zeros((I, J, K)) # ماتریس تخصیص زیرحامل به کاربر
            f_i = f_i_initial_scenario.copy() # فرکانس پردازنده کاربران

            # پارامترهای اولیه کانال (برای مقداردهی اولیه EFKM و تخصیص RB)
            # I: num_uavs, J: num_ues
            a_num_v2i_init_coeffs = np.random.exponential(1, size=(J, K)) # ضرایب فیدینگ برای هر کاربر روی هر زیرحامل
            b_num_v2i_init_coeffs = np.ones(J) # پارامتر دیگر فیدینگ (اینجا ساده‌سازی شده)

            # --- تنظیمات اولیه قبل از حلقه اصلی بهینه‌سازی ---
            g_uav_v2i_for_initial_setup, _ = channel_gain(
                I, J, 0, K, g0, X_UAV_run_initial, Y_UAV_run_initial, h_current, 
                X_UE, Y_UE, None, None, a_num_v2i_init_coeffs, b_num_v2i_init_coeffs
            )

            if IS_UAV_STATIC:
                # برای پهپادهای استاتیک، موقعیت‌ها از initial_uav_position ثابت می‌مانند
                X_UAV = X_UAV_run_initial.copy()
                Y_UAV = Y_UAV_run_initial.copy()
                # EFKM فقط برای تخصیص اولیه کاربر اجرا می‌شود، موقعیت پهپاد تغییر نمی‌کند
                delta_initial_assoc, _, _ = efkm_algorithm(
                    I, J, X_UE, Y_UE, X_UAV, Y_UAV, h_current, g_uav_v2i_for_initial_setup, K,
                    P_th, current_Bw, N0, lambda_efkm, rho_efkm, epsilon_q_efkm, f_i
                )
                delta = delta_initial_assoc
            else: # پهپادها متحرک هستند
                # اجرای اولیه EFKM برای تعیین موقعیت و تخصیص کاربر
                delta_efkm_init_out, X_UAV_after_efkm_init, Y_UAV_after_efkm_init = efkm_algorithm(
                    I, J, X_UE, Y_UE, X_UAV_run_initial, Y_UAV_run_initial, h_current, g_uav_v2i_for_initial_setup, K,
                    P_th, current_Bw, N0, lambda_efkm, rho_efkm, epsilon_q_efkm, f_i
                )
                delta = delta_efkm_init_out
                X_UAV = X_UAV_after_efkm_init.copy()
                Y_UAV = Y_UAV_after_efkm_init.copy()

            # بهره کانال با موقعیت‌های به‌روز شده (یا ثابت) برای تخصیص RB اولیه
            g_uav_v2i_for_initial_rb_assign, _ = channel_gain(
                I, J, 0, K, g0, X_UAV, Y_UAV, h_current, 
                X_UE, Y_UE, None, None, a_num_v2i_init_coeffs, b_num_v2i_init_coeffs
            )
            
            # تخصیص اولیه RB و توان
            p_initial_for_rb_matching = np.ones((I, J, K)) * (P_th / (K * J * 10 if K * J > 0 else 10)) # توان اولیه برای الگوریتم تطبیق NOMA
            if ACCESS_MODE == 'OMA':
                RB_parameter = assign_rbs_oma(I, J, K, delta, g_uav_v2i_for_initial_rb_assign)
            else: # NOMA
                RB_parameter = noma_grouping_matching(I, J, K, I_N, delta, g_uav_v2i_for_initial_rb_assign, p_initial_for_rb_matching)
            
            # مقداردهی اولیه توان بر اساس تخصیص RB
            user_rb_counts = np.sum(RB_parameter, axis=(0, 2)) # تعداد RB های تخصیص یافته به هر کاربر
            for j_user_idx in range(J):
                if user_rb_counts[j_user_idx] > 0:
                    power_per_rb_user = P_th / user_rb_counts[j_user_idx]
                    for i_uav_idx in range(I):
                        for k_rb_idx in range(K):
                            if RB_parameter[i_uav_idx, j_user_idx, k_rb_idx] == 1:
                                p_new_v2i[i_uav_idx, j_user_idx, k_rb_idx] = power_per_rb_user
                else: # اگر کاربری RB نداشته باشد
                     p_new_v2i[:, j_user_idx, :] = 0 # توان ارسالی صفر

            p_old_v2i = p_new_v2i.copy()
            f_i_old = f_i.copy() 
            X_UAV_old = X_UAV.copy() # موقعیت پهپادها برای شروع حلقه اصلی
            Y_UAV_old = Y_UAV.copy()

            tee_iter_convergence_run = [0.0] # تاریخچه TEE برای این اجرا
            ss_iter_convergence_run = [0.0 if CURRENT_SEMANTIC_ENABLED_FLAG else np.nan] # تاریخچه SS
            
            q_input_for_allocation = 1e-1 # مقدار اولیه q برای دینکلباخ
            iter_count = 0
            converged = False

            current_L_max = L_max_sweep
            current_epsilon_TEE = epsilon_TEE_sweep
            current_DINKELBACH_MAX_ITER = DINKELBACH_MAX_ITER_sweep
            current_DINKELBACH_EPSILON = DINKELBACH_EPSILON_sweep

            # --- حلقه اصلی بهینه‌سازی برای یک run ---
            while not converged and iter_count < current_L_max:
                iter_count += 1
                
                # موقعیت پهپادها در ابتدای این تکرار (از تکرار قبل یا مقدار اولیه)
                current_iter_X_UAV = X_UAV_old.copy() 
                current_iter_Y_UAV = Y_UAV_old.copy()

                # ضرایب فیدینگ جدید برای این تکرار
                a_num_v2i_iter_coeffs = np.random.exponential(1, size=(J, K))
                b_num_v2i_iter_coeffs = np.ones(J)
                
                # محاسبه بهره کانال با موقعیت‌های فعلی پهپادها
                g_uav_v2i_current, _ = channel_gain(
                    I, J, 0, K, g0, current_iter_X_UAV, current_iter_Y_UAV, h_current, 
                    X_UE, Y_UE, None, None, a_num_v2i_iter_coeffs, b_num_v2i_iter_coeffs
                )

                # این متغیرها موقعیت و بهره کانال نهایی برای استفاده در تخصیص منابع خواهند بود
                X_UAV_for_resource_alloc_step = current_iter_X_UAV.copy()
                Y_UAV_for_resource_alloc_step = current_iter_Y_UAV.copy()
                g_uav_v2i_for_resource_alloc_step = g_uav_v2i_current.copy()

                if not IS_UAV_STATIC:
                    # اجرای EFKM برای تعیین موقعیت (اگر متحرک باشند) و تخصیص کاربر
                    delta_efkm_iter_out, X_UAV_new_from_efkm, Y_UAV_new_from_efkm = efkm_algorithm(
                        I, J, X_UE, Y_UE, current_iter_X_UAV, current_iter_Y_UAV, h_current, g_uav_v2i_current, K,
                        P_th, current_Bw, N0, lambda_efkm, rho_efkm, epsilon_q_efkm, f_i_old
                    )
                    delta = delta_efkm_iter_out # به‌روزرسانی تخصیص کاربر
                    
                    # اعمال محدودیت سرعت (C4)
                    dist_moved = np.sqrt((X_UAV_new_from_efkm - current_iter_X_UAV)**2 + (Y_UAV_new_from_efkm - current_iter_Y_UAV)**2)
                    max_dist_allowed = v_UAV_max * dt
                    X_UAV_after_speed_constraint = X_UAV_new_from_efkm.copy()
                    Y_UAV_after_speed_constraint = Y_UAV_new_from_efkm.copy()
                    exceeded_speed_indices = np.where(dist_moved > max_dist_allowed + 1e-9)[0]
                    if len(exceeded_speed_indices) > 0:
                        scale_factor = np.clip(max_dist_allowed / (dist_moved[exceeded_speed_indices] + 1e-9), 0, 1)
                        X_UAV_after_speed_constraint[exceeded_speed_indices] = current_iter_X_UAV[exceeded_speed_indices] + (X_UAV_new_from_efkm[exceeded_speed_indices] - current_iter_X_UAV[exceeded_speed_indices]) * scale_factor
                        Y_UAV_after_speed_constraint[exceeded_speed_indices] = current_iter_Y_UAV[exceeded_speed_indices] + (Y_UAV_new_from_efkm[exceeded_speed_indices] - current_iter_Y_UAV[exceeded_speed_indices]) * scale_factor
                    
                    # اعمال محدودیت حداقل فاصله (C5)
                    temp_X_UAV_coll_avoid = X_UAV_after_speed_constraint.copy()
                    temp_Y_UAV_coll_avoid = Y_UAV_after_speed_constraint.copy()
                    adjusted_collision = True; adjust_count_collision = 0; max_adjust_iters_collision = 20
                    while adjusted_collision and adjust_count_collision < max_adjust_iters_collision:
                        adjusted_collision = False; adjust_count_collision += 1
                        for i_uav_check in range(I):
                            for j_uav_check_other in range(i_uav_check + 1, I):
                                dist_sq_val = (temp_X_UAV_coll_avoid[i_uav_check] - temp_X_UAV_coll_avoid[j_uav_check_other])**2 + \
                                              (temp_Y_UAV_coll_avoid[i_uav_check] - temp_Y_UAV_coll_avoid[j_uav_check_other])**2
                                if dist_sq_val < d_min_uav**2 - 1e-9:
                                    adjusted_collision = True
                                    dist_val = np.sqrt(dist_sq_val + 1e-9)
                                    overlap_val = max(0, d_min_uav - dist_val)
                                    dx_val = temp_X_UAV_coll_avoid[j_uav_check_other] - temp_X_UAV_coll_avoid[i_uav_check]
                                    dy_val = temp_Y_UAV_coll_avoid[j_uav_check_other] - temp_Y_UAV_coll_avoid[i_uav_check]
                                    push_factor_val = overlap_val / (dist_val + 1e-9) / 2.0
                                    temp_X_UAV_coll_avoid[i_uav_check] -= dx_val * push_factor_val
                                    temp_Y_UAV_coll_avoid[i_uav_check] -= dy_val * push_factor_val
                                    temp_X_UAV_coll_avoid[j_uav_check_other] += dx_val * push_factor_val
                                    temp_Y_UAV_coll_avoid[j_uav_check_other] += dy_val * push_factor_val
                    
                    X_UAV_for_resource_alloc_step = temp_X_UAV_coll_avoid.copy()
                    Y_UAV_for_resource_alloc_step = temp_Y_UAV_coll_avoid.copy()

                    # محاسبه مجدد بهره کانال با موقعیت‌های جدید پهپادها
                    g_uav_v2i_for_resource_alloc_step, _ = channel_gain(
                        I, J, 0, K, g0, X_UAV_for_resource_alloc_step, Y_UAV_for_resource_alloc_step, h_current,
                        X_UE, Y_UE, None, None, a_num_v2i_iter_coeffs, b_num_v2i_iter_coeffs
                    )
                else: # پهپادها استاتیک هستند
                    # EFKM فقط برای تخصیص کاربر با موقعیت ثابت پهپادها اجرا می‌شود
                    delta_static_assoc_iter, _, _ = efkm_algorithm(
                        I, J, X_UE, Y_UE, current_iter_X_UAV, current_iter_Y_UAV, h_current, g_uav_v2i_current, K,
                        P_th, current_Bw, N0, lambda_efkm, rho_efkm, epsilon_q_efkm, f_i_old
                    )
                    delta = delta_static_assoc_iter
                    # موقعیت و بهره کانال برای تخصیص منابع همان مقادیر اولیه این تکرار باقی می‌مانند
                    # X_UAV_for_resource_alloc_step = current_iter_X_UAV
                    # Y_UAV_for_resource_alloc_step = current_iter_Y_UAV
                    # g_uav_v2i_for_resource_alloc_step = g_uav_v2i_current

                # تخصیص زیرحامل (RB) بر اساس حالت دسترسی (OMA/NOMA)
                # با استفاده از delta به‌روز شده و g_uav_v2i_for_resource_alloc_step
                if ACCESS_MODE == 'OMA':
                    RB_parameter = assign_rbs_oma(I, J, K, delta, g_uav_v2i_for_resource_alloc_step)
                else: # NOMA
                    RB_parameter = noma_grouping_matching(I, J, K, I_N, delta, g_uav_v2i_for_resource_alloc_step, p_old_v2i)

                # تخصیص توان و فرکانس پردازنده با استفاده از الگوریتم دینکلباخ
                p_new_v2i, f_i = allocate_power_frequency_dinkelbach(
                    I, J, K, P_th, f_max, current_tau_c, T_proc, C_cpu, M_i_tokens, 
                    delta, RB_parameter, g_uav_v2i_for_resource_alloc_step, N0, current_Bw, I_N, 
                    p_old_v2i, f_i_old, max(q_input_for_allocation, Q_FLOOR),
                    current_DINKELBACH_MAX_ITER, current_DINKELBACH_EPSILON, SUBGRADIENT_STEP_SIZE,
                    current_P_PU_total_scenario_val, # توان مصرفی پهپادها برای این سناریو (حرکتی یا شناوری)
                    semantic_enabled=CURRENT_SEMANTIC_ENABLED_FLAG
                )

                # محاسبه نرخ کل سیستم
                R_ij_k = users_rate(
                    I, J, K, N0, I_N, p_new_v2i, RB_parameter, g_uav_v2i_for_resource_alloc_step, 
                    delta, current_Bw, access_mode=ACCESS_MODE
                )
                R_T = np.sum(R_ij_k)
                if not np.isfinite(R_T): R_T = 0.0

                # محاسبه توان مصرفی کل
                f_safe_for_eta = np.maximum(f_i, 1e-9) # جلوگیری از تقسیم بر صفر یا لاگ صفر
                eta_i = np.ones(J) # بازدهی کدینگ معنایی
                if CURRENT_SEMANTIC_ENABLED_FLAG and current_tau_c > 0 and C_cpu > 0 and M_i_tokens > 0:
                    eta_i = np.clip((f_safe_for_eta * T_proc) / (C_cpu * M_i_tokens), 0.01, 1.0) 
                
                P_semantic_total = np.sum(current_tau_c * f_i**3)
                # توان ارسالی موثر با در نظر گرفتن بازدهی معنایی
                P_transmit_effective_total = np.sum(eta_i[np.newaxis, :, np.newaxis] * p_new_v2i * RB_parameter) 
                
                P_total_consumption = max(current_P_PU_total_scenario_val + P_semantic_total + P_transmit_effective_total, 1e-9) # جلوگیری از تقسیم بر صفر
                
                current_tee_val_iter = R_T / P_total_consumption if P_total_consumption > 1e-9 else 0.0
                if not np.isfinite(current_tee_val_iter): current_tee_val_iter = 0.0
                tee_iter_convergence_run.append(current_tee_val_iter)

                # محاسبه شباهت معنایی میانگین
                current_avg_ss_val_iter = np.nan
                if CURRENT_SEMANTIC_ENABLED_FLAG:
                    ss_per_user_list_iter = []
                    # نرخ میانگین هر کاربر بر حسب مگابیت بر ثانیه
                    avg_rates_user_mbps = np.sum(R_ij_k, axis=(0, 2)) / 1e6 
                    if BERT_AVAILABLE and len(original_medical_reports) == J:
                        for user_idx_ss in range(J):
                            rate_val_ss = max(0, avg_rates_user_mbps[user_idx_ss] if np.isfinite(avg_rates_user_mbps[user_idx_ss]) else 0)
                            reconstructed_report = simulate_reconstruction(original_medical_reports[user_idx_ss], rate_val_ss)
                            ss_per_user_list_iter.append(calculate_bert_similarity(original_medical_reports[user_idx_ss], reconstructed_report, bert_model, bert_tokenizer))
                    else: # اگر BERT در دسترس نباشد، از مدل ساده‌سازی شده استفاده می‌شود
                        safe_rates_mbps_ss = np.maximum(0, avg_rates_user_mbps)
                        # فرمول ساده‌سازی شده برای شباهت معنایی بر اساس نرخ
                        ss_per_user_list_iter = (epsilon_s + (1 - epsilon_s) * (1 - np.exp(-safe_rates_mbps_ss * 0.5))).tolist() 
                    current_avg_ss_val_iter = np.mean(np.nan_to_num(np.clip(ss_per_user_list_iter,0,1.0))) if J > 0 and ss_per_user_list_iter else 1.0
                ss_iter_convergence_run.append(current_avg_ss_val_iter)
                
                # بررسی شرایط همگرایی
                converged_tee_check_iter = False
                if iter_count > 1:
                    tee_change_relative = abs(tee_iter_convergence_run[-1] - tee_iter_convergence_run[-2]) / (abs(tee_iter_convergence_run[-2]) + 1e-12)
                    if tee_change_relative < current_epsilon_TEE: 
                        converged_tee_check_iter = True
                    elif tee_iter_convergence_run[-1] < tee_iter_convergence_run[-2] * 0.9 and iter_count > 10 : # شرط توقف در صورت کاهش شدید TEE
                        converged = True 
                
                if not converged and converged_tee_check_iter:
                    if CURRENT_SEMANTIC_ENABLED_FLAG:
                        if not np.isnan(current_avg_ss_val_iter) and current_avg_ss_val_iter >= epsilon_s:
                            converged = True
                        elif np.isnan(current_avg_ss_val_iter) and iter_count > current_L_max / 2 : # اگر SS محاسبه نشود و نیمی از تکرارها گذشته باشد
                            converged = True 
                    else: # اگر ارتباط معنایی فعال نباشد، فقط همگرایی TEE کافی است
                        converged = True
                
                if iter_count >= current_L_max and not converged: # رسیدن به حداکثر تکرار
                    converged = True

                # به‌روزرسانی متغیرها برای تکرار بعدی
                if not converged:
                    p_old_v2i = p_new_v2i.copy()
                    f_i_old = f_i.copy()
                    X_UAV_old = X_UAV_for_resource_alloc_step.copy() # موقعیت پهپادها برای شروع تکرار بعدی
                    Y_UAV_old = Y_UAV_for_resource_alloc_step.copy()
                    q_input_for_allocation = current_tee_val_iter
            
            # --- پایان حلقه بهینه‌سازی برای یک run ---
            tee_values_for_current_run_set.append(tee_iter_convergence_run[-1])
            
            # ذخیره تاریخچه همگرایی برای آخرین ارتفاع (یا یک ارتفاع مرجع) - فقط برای run اول
            if run == 0 and (h_current == h_sweep_values[-1] or len(h_sweep_values) == 1):
                 all_tee_iterations_history_ref_h[scenario_name] = tee_iter_convergence_run[1:] # بدون مقدار اولیه صفر
                 all_ss_iterations_history_ref_h[scenario_name] = [s for s in ss_iter_convergence_run[1:] if not np.isnan(s)]


        # میانگین TEE برای این سناریو و این ارتفاع
        avg_tee_for_this_config = np.mean(tee_values_for_current_run_set) if tee_values_for_current_run_set else 0.0
        final_tee_vs_h_results[scenario_name].append(avg_tee_for_this_config)
        print(f"  Avg TEE for {scenario_name} at h={h_current}m over {num_runs_per_config} run(s): {avg_tee_for_this_config:.6e}")

# --- پایان تمام شبیه‌سازی‌ها ---
simulation_end_total_time = time.time()
print(f"\n<<<<< Total Simulation Time for All Altitudes: {simulation_end_total_time - simulation_start_total_time:.2f} seconds >>>>>")

# --- رسم نمودار TEE در مقابل ارتفاع h ---
plt.figure(figsize=(12, 8)) # افزایش اندازه نمودار
for sc_conf_plot in scenarios:
    name_plot = sc_conf_plot['name']
    if name_plot in final_tee_vs_h_results and final_tee_vs_h_results[name_plot]:
        num_h_points_plot = len(h_sweep_values)
        tee_data_points_plot = final_tee_vs_h_results[name_plot][:num_h_points_plot]
        plt.plot(h_sweep_values[:len(tee_data_points_plot)], tee_data_points_plot,
                 color=sc_conf_plot['color'], 
                 marker=sc_conf_plot['marker'][-2] if len(sc_conf_plot['marker']) >1 and sc_conf_plot['marker'][-2] != '-' else 'o',
                 linestyle=sc_conf_plot['marker'][-1:] if sc_conf_plot['marker'][-1:] in ['-', '--', '-.', ':'] else '-',
                 label=name_plot, linewidth=2, markersize=8) # افزایش ضخامت خط و اندازه نشانگر
plt.xlabel("UAV Altitude (h) [meters]", fontsize=14)
plt.ylabel("Average Total Energy Efficiency (TEE) [bits/Joule]", fontsize=14)
plt.title("TEE vs. UAV Altitude for Different Scenarios", fontsize=16)
plt.xticks(h_sweep_values, fontsize=12)
plt.yticks(fontsize=12)
plt.grid(True, which="both", ls="--", alpha=0.7) # تغییر سبک گرید
plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig("tee_vs_altitude_comparison_updated.png", dpi=300) # افزایش کیفیت تصویر ذخیره شده
plt.show()


# --- رسم نمودارهای همگرایی برای آخرین ارتفاع (یا ارتفاع مرجع) ---
reference_h_for_convergence_plot = h_sweep_values[-1]
if any(all_tee_iterations_history_ref_h[s_conv['name']] for s_conv in scenarios):
    plt.figure(figsize=(18, 7)) # افزایش اندازه نمودار
    
    # نمودار همگرایی TEE
    plt.subplot(1, 2, 1)
    for sc_conf_plot_conv_tee in scenarios:
        name_plot_conv_tee = sc_conf_plot_conv_tee['name']
        if name_plot_conv_tee in all_tee_iterations_history_ref_h and all_tee_iterations_history_ref_h[name_plot_conv_tee]:
            iterations_plot_tee = range(1, len(all_tee_iterations_history_ref_h[name_plot_conv_tee]) + 1)
            plt.plot(iterations_plot_tee, all_tee_iterations_history_ref_h[name_plot_conv_tee],
                     color=sc_conf_plot_conv_tee['color'], 
                     marker=sc_conf_plot_conv_tee['marker'][-2] if len(sc_conf_plot_conv_tee['marker']) >1 and sc_conf_plot_conv_tee['marker'][-2] != '-' else '',
                     linestyle=sc_conf_plot_conv_tee['marker'][-1:] if sc_conf_plot_conv_tee['marker'][-1:] in ['-', '--', '-.', ':'] else '-',
                     label=name_plot_conv_tee, linewidth=1.5)
    plt.xlabel("Iteration", fontsize=14)
    plt.ylabel("Total Energy Efficiency (TEE) [bits/Joule]", fontsize=14)
    plt.title(f"TEE Convergence (at h={reference_h_for_convergence_plot}m)", fontsize=16)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.7)
    plt.legend(fontsize=12)

    # نمودار همگرایی SS
    plt.subplot(1, 2, 2)
    has_ss_data_to_plot_ref_h_conv = any(sc_conf_ss['semantic_enabled'] and sc_conf_ss['name'] in all_ss_iterations_history_ref_h and all_ss_iterations_history_ref_h[sc_conf_ss['name']] for sc_conf_ss in scenarios)
    if has_ss_data_to_plot_ref_h_conv:
        for sc_conf_plot_conv_ss in scenarios:
            name_plot_conv_ss = sc_conf_plot_conv_ss['name']
            if sc_conf_plot_conv_ss['semantic_enabled'] and name_plot_conv_ss in all_ss_iterations_history_ref_h and all_ss_iterations_history_ref_h[name_plot_conv_ss]:
                iterations_plot_ss = range(1, len(all_ss_iterations_history_ref_h[name_plot_conv_ss]) + 1)
                plt.plot(iterations_plot_ss, all_ss_iterations_history_ref_h[name_plot_conv_ss],
                         color=sc_conf_plot_conv_ss['color'], 
                         marker=sc_conf_plot_conv_ss['marker'][-2] if len(sc_conf_plot_conv_ss['marker']) >1 and sc_conf_plot_conv_ss['marker'][-2] != '-' else '',
                         linestyle=sc_conf_plot_conv_ss['marker'][-1:] if sc_conf_plot_conv_ss['marker'][-1:] in ['-', '--', '-.', ':'] else '-',
                         label=name_plot_conv_ss, linewidth=1.5)
        plt.axhline(y=epsilon_s, color='black', linestyle='--', label=f'SS Threshold ({epsilon_s})', linewidth=1.5)
        plt.xlabel("Iteration", fontsize=14)
        plt.ylabel("Average Semantic Similarity (SS)", fontsize=14)
        plt.title(f"SS Convergence (at h={reference_h_for_convergence_plot}m)", fontsize=16)
        plt.ylim(max(0, epsilon_s - 0.2), 1.05) # تنظیم محدوده نمایش محور Y
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.grid(True, which="both", ls="--", alpha=0.7)
        plt.legend(fontsize=12)
    else:
        plt.text(0.5, 0.5, "No SS data for semantic-disabled scenarios\nor BERT was unavailable for reference h.",
                 horizontalalignment='center', verticalalignment='center', transform=plt.gca().transAxes, fontsize=12)
        plt.title(f"Semantic Similarity (at h={reference_h_for_convergence_plot}m - No Data)", fontsize=16)
        plt.xticks([]) # حذف تیک‌های محور X و Y
        plt.yticks([])

    plt.tight_layout()
    plt.savefig(f"scenario_convergence_at_h{reference_h_for_convergence_plot}_updated.png", dpi=300)
    plt.show()
else:
    print(f"\nNo convergence data available to plot for reference altitude h={reference_h_for_convergence_plot}m.")


# چاپ خلاصه نتایج نهایی برای TEE در مقابل h
print("\n===== Summary of Final TEE vs. UAV Altitude (h) =====")
header_line = f"{'Altitude (m)':<15}"
for sc_conf_print_sum in scenarios: # استفاده از نام متغیر جدید برای جلوگیری از تداخل
    header_line += f" | {sc_conf_print_sum['name']:<22}" # افزایش عرض ستون برای نام‌های طولانی‌تر
print(header_line)
print("-" * len(header_line))
for i_h_val, h_val_print_sum in enumerate(h_sweep_values):
    row_line = f"{h_val_print_sum:<15}"
    for sc_conf_print_sum_inner in scenarios: # استفاده از نام متغیر جدید
        tee_val_print_sum = np.nan
        if sc_conf_print_sum_inner['name'] in final_tee_vs_h_results and i_h_val < len(final_tee_vs_h_results[sc_conf_print_sum_inner['name']]):
             tee_val_print_sum = final_tee_vs_h_results[sc_conf_print_sum_inner['name']][i_h_val]
        row_line += f" | {tee_val_print_sum:<22.4e}" # تطبیق عرض ستون
    print(row_line)

