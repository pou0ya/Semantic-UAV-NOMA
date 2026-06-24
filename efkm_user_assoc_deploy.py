# efkm_user_assoc_deploy.py
import numpy as np

def calculate_average_gain(g_uav_v2i, K):
    """میانگین بهره کانال روی تمام زیرحامل‌ها را محاسبه می‌کند."""
    # g_uav_v2i shape: (I, J, K)
    # خروجی: (I, J)
    return np.mean(g_uav_v2i, axis=2)

# --- امضای تابع تغییر کرده و محاسبه مطلوبیت اصلاح شده ---
def efkm_algorithm(I, J, X_UE, Y_UE, X_UAV_curr, Y_UAV_curr, h, g_uav_v2i, K, P_th, Bw, N0, lambda_efkm, rho_efkm, epsilon_q, f_i_current, max_iter=20):
    """
    الگوریتم EFKM برای ارتباط کاربر-پهپاد و جایابی پهپاد.

    Args:
        I: تعداد پهپادها
        J: تعداد کاربران
        X_UE, Y_UE: موقعیت کاربران (بردار J تایی)
        X_UAV_curr, Y_UAV_curr: موقعیت فعلی پهپادها (بردار I تایی)
        h: ارتفاع پهپاد
        g_uav_v2i: بهره کانال (I x J x K)
        K: تعداد زیرحامل‌ها
        P_th: بودجه توان کاربر (برای محاسبه اولیه نرخ)
        Bw: پهنای باند هر زیرحامل
        N0: توان نویز
        lambda_efkm, rho_efkm: ضرایب تنظیم در تابع مطلوبیت (Eq. 15)
        epsilon_q: آستانه همگرایی برای موقعیت پهپادها
        f_i_current: فرکانس CPU فعلی کاربران (بردار J تایی) - برای جریمه بار
        max_iter: حداکثر تکرار الگوریتم EFKM

    Returns:
        tuple: (delta, X_UAV_new, Y_UAV_new)
               delta: ماتریس ارتباط جدید (I x J)
               X_UAV_new, Y_UAV_new: موقعیت‌های جدید پهپادها (بردار I تایی)
    """
    X_UAV_new = X_UAV_curr.copy()
    Y_UAV_new = Y_UAV_curr.copy()
    delta = np.zeros((I, J)) # ماتریس ارتباط (دودویی) - مقدار اولیه
    q_UE = np.stack((X_UE, Y_UE), axis=-1) # Shape: (J, 2)
    N_j_prev = np.zeros(I) # بار اولیه پهپادها صفر

    # اطمینان از اینکه f_i_current شکل درستی دارد
    if f_i_current.shape != (J,):
         raise ValueError(f"Shape of f_i_current {f_i_current.shape} does not match J ({J})")


    for iter_efkm in range(max_iter):
        # print(f"  EFKM Iteration: {iter_efkm + 1}") # برای دیباگ
        X_UAV_prev_iter = X_UAV_new.copy()
        Y_UAV_prev_iter = Y_UAV_new.copy()
        q_UAV = np.stack((X_UAV_new, Y_UAV_new), axis=-1) # Shape: (I, 2)

        # --- محاسبه میانگین بهره کانال ---
        avg_gain = calculate_average_gain(g_uav_v2i, K) # Shape: (I, J)

        # --- محاسبه عضویت فازی (Eq. 14) ---
        sum_avg_gain_per_user = np.sum(avg_gain, axis=0) # Shape: (J,)
        fuzzy_membership = np.divide(avg_gain, sum_avg_gain_per_user[np.newaxis, :],
                                    out=np.zeros_like(avg_gain),
                                    where=sum_avg_gain_per_user[np.newaxis, :] != 0) # Shape: (I, J)

        # --- محاسبه تابع مطلوبیت (Eq. 15 - اصلاح شده) ---
        utility = np.zeros((I, J))
        # تقریب نرخ با استفاده از میانگین بهره و توان ثابت (مثلا P_th/K)
        power_estimate = P_th / K # تخمین ساده توان در هر RB
        rate_estimate = (Bw / K) * np.log2(1 + np.divide(power_estimate * avg_gain, N0, out=np.zeros_like(avg_gain), where=avg_gain!=0))

        # محاسبه فاصله دو بعدی
        dist_sq = np.sum((q_UAV[:, np.newaxis, :] - q_UE[np.newaxis, :, :])**2, axis=2) # Shape: (I, J)

        # محاسبه مطلوبیت با جریمه بار اصلاح شده
        f_i_safe = np.maximum(f_i_current, 1e-9) # جلوگیری از تقسیم بر صفر
        # جریمه بار: rho * (تعداد کاربران فعلی پهپاد / فرکانس کاربر)
        load_penalty_term = rho_efkm * (N_j_prev[:, np.newaxis] / f_i_safe[np.newaxis, :])

        utility = fuzzy_membership * rate_estimate \
                  - lambda_efkm * dist_sq \
                  - load_penalty_term # جمله جریمه بار اصلاح شده

        # --- تخصیص کاربر به پهپاد با بیشترین مطلوبیت ---
        delta_new = np.zeros((I, J))
        best_uav_indices = np.argmax(utility, axis=0) # Shape: (J,)
        delta_new[best_uav_indices, np.arange(J)] = 1
        delta = delta_new # به‌روزرسانی ماتریس ارتباط

        # --- به‌روزرسانی موقعیت پهپادها (Eq. 16) ---
        N_j = np.sum(delta, axis=1) # تعداد کاربران جدید هر پهپاد
        for i_uav in range(I):
            associated_user_indices = np.where(delta[i_uav, :] == 1)[0]
            if N_j[i_uav] > 0:
                centroid = np.mean(q_UE[associated_user_indices, :], axis=0)
                X_UAV_new[i_uav] = centroid[0]
                Y_UAV_new[i_uav] = centroid[1]
            # else: موقعیت پهپاد بدون کاربر تغییر نمی‌کند

        # به‌روزرسانی N_j_prev برای تکرار بعد EFKM
        N_j_prev = N_j.copy()

        # --- بررسی همگرایی موقعیت پهپادها ---
        position_change = np.sqrt((X_UAV_new - X_UAV_prev_iter)**2 + (Y_UAV_new - Y_UAV_prev_iter)**2)
        if np.all(position_change < epsilon_q):
            # print(f"  EFKM converged in {iter_efkm + 1} iterations.") # برای دیباگ
            break

    # if iter_efkm == max_iter - 1:
    #     print("  EFKM reached max iterations.") # برای دیباگ

    return delta, X_UAV_new, Y_UAV_new