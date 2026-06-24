import numpy as np

# پارامتر access_mode به امضای تابع اضافه شده است
def users_rate(I, J, K, N0, I_N, power_alloc, rb_alloc, g_uav_v2i, user_assoc, Bw, access_mode='NOMA'):
    """نرخ هر کاربر را با در نظر گرفتن تداخل NOMA و تداخل بین پهپادی محاسبه می‌کند.
       (بر اساس فرمول‌های 4 و 5 مقاله)

    Args:
        I (int): تعداد پهپادها
        J (int): تعداد کاربران IoMT (UEs)
        K (int): تعداد زیرحامل‌ها (RBs)
        N0 (float): توان نویز (وات) (\sigma_w^2 در مقاله)
        I_N (int): فاکتور NOMA (حداکثر کاربر در هر RB در یک خوشه)
        power_alloc (ndarray): ماتریس تخصیص توان p_ij^k (I x J x K)
        rb_alloc (ndarray): ماتریس تخصیص RB delta_ij^k (I x J x K), برابر 1 اگر RB k به کاربر j تحت پهپاد i تخصیص یابد
        g_uav_v2i (ndarray): ماتریس بهره کانال g_ij^k (I x J x K)
        user_assoc (ndarray): ماتریس ارتباط کاربر delta_ij (I x J), برابر 1 اگر کاربر j به پهپاد i متصل باشد
        Bw (float): پهنای باند هر زیرحامل (Hz)
        access_mode (str): حالت دسترسی، 'NOMA' یا 'OMA'

    Returns:
        ndarray: ماتریس نرخ R_ij^k برای هر کاربر-پهپاد-زیرحامل (I x J x K)
    """
    rate_of_each_user = np.zeros((I, J, K))
    effective_power = power_alloc * rb_alloc

    for i_uav in range(I):
        for j_user in range(J):
            if user_assoc[i_uav, j_user] == 1: # کاربر به این پهپاد متصل است
                for k_rb in range(K):
                    if rb_alloc[i_uav, j_user, k_rb] == 1: # این RB به این کاربر تخصیص یافته است

                        # --- محاسبه تداخل بین خوشه‌ای (Inter-Cluster Interference) ---
                        inter_cluster_interference = 0
                        for i_prime_uav in range(I):
                            if i_prime_uav != i_uav: # تداخل از سایر پهپادها
                                # جمع توان دریافتی از تمام کاربرانی که به پهپاد i_prime_uav متصل هستند و از RB k_rb استفاده می‌کنند
                                # بهره کانال باید از کاربر مزاحم (متصل به i_prime_uav) به پهپاد قربانی (i_uav) باشد.
                                # فرض: g_uav_v2i[victim_uav, interfering_user, rb]
                                users_on_interfering_uav_k = np.where(rb_alloc[i_prime_uav, :, k_rb] == 1)[0]
                                for j_interfering in users_on_interfering_uav_k:
                                     if user_assoc[i_prime_uav, j_interfering] == 1 : # اطمینان از اتصال کاربر مزاحم به پهپاد مزاحم
                                        inter_cluster_interference += effective_power[i_prime_uav, j_interfering, k_rb] * g_uav_v2i[i_uav, j_interfering, k_rb]


                        # --- محاسبه تداخل NOMA (Intra-Cluster NOMA Interference) ---
                        noma_interference = 0
                        if access_mode == 'NOMA': # محاسبه تداخل NOMA فقط در حالت NOMA
                            # پیدا کردن سایر کاربرانی که در *همان* خوشه (تحت سرویس i_uav) از *همان* RB (k_rb) استفاده می‌کنند
                            noma_group_indices = [j_other for j_other in range(J)
                                                  if rb_alloc[i_uav, j_other, k_rb] == 1 and j_other != j_user]

                            if noma_group_indices:
                                current_user_gain = g_uav_v2i[i_uav, j_user, k_rb]
                                for j_other_user in noma_group_indices:
                                    other_user_gain = g_uav_v2i[i_uav, j_other_user, k_rb]
                                    # طبق مقاله، تداخل روی کاربر i از کاربران ضعیف‌تر i'' است (g_i'' < g_i)
                                    # این به این معنی است که کاربر قوی‌تر ( بهره بیشتر) از سیگنال کاربران ضعیف‌تر (بهره کمتر) که هنوز کدگشایی نشده‌اند، تداخل می‌بیند.
                                    if other_user_gain < current_user_gain: # اگر کاربر دیگر ضعیف‌تر است
                                        noma_interference += effective_power[i_uav, j_other_user, k_rb] * g_uav_v2i[i_uav, j_other_user, k_rb]
                        
                        # --- محاسبه SINR ---
                        signal_power = effective_power[i_uav, j_user, k_rb] * g_uav_v2i[i_uav, j_user, k_rb]
                        total_interference_plus_noise = inter_cluster_interference + noma_interference + N0

                        # --- محاسبه نرخ ---
                        if total_interference_plus_noise > 1e-30:
                           sinr = signal_power / total_interference_plus_noise
                           sinr = max(sinr, 0) # اطمینان از مثبت بودن SINR
                           rate_of_each_user[i_uav, j_user, k_rb] = Bw * np.log2(1 + sinr)
                        elif signal_power > 1e-30 : # تداخل و نویز صفر، اما سیگنال وجود دارد
                           rate_of_each_user[i_uav, j_user, k_rb] = Bw * np.log2(1 + signal_power / 1e-30) # نرخ بسیار بالا
                        else: # سیگنال، تداخل و نویز همگی (نزدیک به) صفر
                           rate_of_each_user[i_uav, j_user, k_rb] = 0.0
                           
    return rate_of_each_user