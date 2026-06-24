import numpy as np

def channel_gain(I, J, N, K, g0, X_UAV, Y_UAV, h, X_V2I, Y_V2I, X_V2V, Y_V2V, a_num_v2i, b_num_v2i, zeta=1.0):
    """
    بهره کانال را بین پهپادها و کاربران V2I و همچنین بین کاربران V2V و V2I محاسبه می‌کند.
    این نسخه شامل مدلی برای CSI غیر ایده‌آل (imperfect) بر اساس پارامتر zeta است.
    
    Args:
        I (int): تعداد پهپادها
        J (int): تعداد کاربران V2I
        N (int): تعداد کاربران V2V
        K (int): تعداد بلوک‌های منابع (RBs)
        g0 (float): افت مسیر در فاصله مرجع
        X_UAV, Y_UAV (ndarray): مختصات پهپادها
        h (float): ارتفاع پهپادها
        X_V2I, Y_V2I (ndarray): مختصات کاربران V2I
        X_V2V, Y_V2V (ndarray): مختصات کاربران V2V
        a_num_v2i (ndarray): محوشدگی در مقیاس کوچک برای V2I
        b_num_v2i (ndarray): محوشدگی در مقیاس بزرگ برای V2I
        zeta (float): ضریب دقت تخمین کانال. zeta=1.0 به معنای CSI ایده‌آل است.
                      zeta < 1.0 خطای تخمین را وارد مدل می‌کند.
    
    Returns:
        tuple: (g_uav_v2i, g_v2v_v2i) ماتریس‌های بهره کانال
    """
    # 1: محاسبه فاصله (پهپاد به V2I)
    dis_uav_v2i = np.zeros((I, J))
    for i in range(I):
        for j in range(J):
            dis_uav_v2i[i,j] = np.sqrt((X_UAV[i]-X_V2I[j])**2 + 
                                      (Y_UAV[i]-Y_V2I[j])**2 + 
                                      h**2)
    
    # 2: محاسبه بهره کانال (برداری شده برای سرعت بیشتر)
    path_loss = g0 * (dis_uav_v2i**-2)
    g_uav_v2i_perfect = (path_loss[:, :, np.newaxis] * a_num_v2i[np.newaxis, :, :] * b_num_v2i[np.newaxis, :, np.newaxis])

    # --- مدل CSI غیر ایده‌آل ---
    if zeta < 1.0 and zeta >= 0.0:
        # بازسازی کانال مختلط h از روی بهره توان آن g_perfect.
        random_phase = np.exp(1j * 2 * np.pi * np.random.rand(I, J, K))
        h_perfect = np.sqrt(g_uav_v2i_perfect) * random_phase
        
        # تولید خطای گوسی مختلط با واریانس ۱ (CN(0, 1))
        phi_cn_0_1 = (np.random.normal(scale=np.sqrt(0.5), size=(I, J, K)) +
                      1j * np.random.normal(scale=np.sqrt(0.5), size=(I, J, K)))

        # *** FIX: The error term's power must be scaled by the actual channel power. ***
        # The error term phi should have a variance equal to the perfect channel gain,
        # so that E[|h_estimated|^2] = E[|h_perfect|^2].
        # We model the error as phi = sqrt(g_perfect) * CN(0,1).
        phi_error = np.sqrt(g_uav_v2i_perfect) * phi_cn_0_1

        # ضریب کانال تخمین‌زده شده بر اساس مدل
        # h_estimated = zeta * h_perfect + sqrt(1 - zeta^2) * phi
        h_estimated = zeta * h_perfect + np.sqrt(1 - zeta**2) * phi_error

        # بهره کانال تخمین‌زده شده، مربع اندازه ضریب تخمینی است
        g_uav_v2i = np.abs(h_estimated)**2
    else: # حالت CSI ایده‌آل (zeta=1) یا ورودی نامعتبر
        g_uav_v2i = g_uav_v2i_perfect

    # بهره کانال V2V به V2I (طبق درخواست بدون تغییر باقی مانده است)
    g_v2v_v2i = np.zeros((J, N, K))
    if N > 0 and X_V2V is not None and Y_V2V is not None:
        dis_v2v_v2i = np.zeros((J, N))
        for j in range(J):
            for n in range(N):
                dis_v2v_v2i[j,n] = np.sqrt((X_V2I[j]-X_V2V[n])**2 + 
                                         (Y_V2I[j]-Y_V2V[n])**2)
        
        a_num_v2i_v2v = np.random.exponential(1, size=(J, K))
        b_v2v_v2i = np.random.lognormal(0, 1, size=(J, N))
        
        for j in range(J):
            for n in range(N):
                for k in range(K):
                    if dis_v2v_v2i[j,n] > 1e-9:
                        g_v2v_v2i[j,n,k] = a_num_v2i_v2v[j,k] * b_v2v_v2i[j,n] * (dis_v2v_v2i[j,n]**-2)
    
    return g_uav_v2i, g_v2v_v2i
