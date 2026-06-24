# noma_sc_assignment.py
import numpy as np
from efkm_user_assoc_deploy import calculate_average_gain # استفاده مجدد از تابع محاسبه میانگین بهره

def noma_grouping_matching(I, J, K, I_N, delta, g_uav_v2i, p_alloc_estimate):
    """
    الگوریتم تخصیص زیرحامل NOMA مبتنی بر گروه‌بندی-تطبیق (Algorithm 2).

    Args:
        I: تعداد پهپادها
        J: تعداد کاربران
        K: تعداد زیرحامل‌ها
        I_N: فاکتور NOMA
        delta: ماتریس ارتباط کاربر-پهپاد (I x J)
        g_uav_v2i: ماتریس بهره کانال (I x J x K)
        p_alloc_estimate: تخمینی از تخصیص توان (برای محاسبه تداخل در Eq. 17) - مثلا p_old_v2i

    Returns:
        ndarray: RB_parameter: ماتریس تخصیص RB (I x J x K)
    """
    RB_parameter = np.zeros((I, J, K))
    avg_gain = calculate_average_gain(g_uav_v2i, K) # Shape: (I, J)

    for i_uav in range(I):
        associated_user_indices = np.where(delta[i_uav, :] == 1)[0]
        N_j = len(associated_user_indices) # تعداد کاربران متصل به پهپاد i_uav

        if N_j == 0:
            continue # هیچ کاربری به این پهپاد متصل نیست

        # مرتب‌سازی کاربران متصل بر اساس *میانگین* بهره کانال نزولی
        user_avg_gains = avg_gain[i_uav, associated_user_indices]
        sorted_indices_local = np.argsort(user_avg_gains)[::-1] # ایندکس‌های محلی نزولی
        sorted_indices_global = associated_user_indices[sorted_indices_local] # ایندکس‌های اصلی کاربران مرتب شده

        # --- مرحله گروه‌بندی کاربران (User Grouping) ---
        # تعداد گروه‌های NOMA مورد نیاز
        if N_j <= I_N: # اگر تعداد کاربران کمتر یا مساوی فاکتور نوما است
             num_groups = N_j
             effective_I_N = 1 # هر کاربر یک گروه جدا
        else:
             # طبق فرمول در Algorithm 2 خط 6 (با theta)
             num_groups = N_j // I_N + (1 if N_j % I_N > 0 else 0)
             effective_I_N = I_N # حداکثر I_N کاربر در هر گروه

        #print(f"  UAV {i_uav}: {N_j} users, forming {num_groups} NOMA groups (I_N={effective_I_N})")

        noma_groups = [] # لیستی از لیست‌ها، هر لیست داخلی شامل ایندکس کاربران یک گروه NOMA
        # قانون گروه‌بندی الهام گرفته از [41] (طبق متن مقاله)
        # کاربران با بهره بالاتر به عنوان سرگروه انتخاب می‌شوند
        current_user_idx_in_sorted_list = 0
        for g_idx in range(num_groups):
            group = []
            # اضافه کردن کاربران به گروه بر اساس الگوی ذکر شده (g_zj, g_IN+z,j, ...)
            # این الگو کمی مبهم است. یک روش معمول:
            # کاربر قوی (سرگروه) + کاربران ضعیف‌تر
            group_head_idx_local = g_idx
            if group_head_idx_local < len(sorted_indices_global):
                 group.append(sorted_indices_global[group_head_idx_local])

            # اضافه کردن کاربران ضعیف‌تر به گروه
            # کاربران باقی‌مانده به صورت چرخشی اضافه می‌شوند
            for i in range(1, effective_I_N):
                 weak_user_idx_local = g_idx + i * num_groups
                 if weak_user_idx_local < len(sorted_indices_global):
                     group.append(sorted_indices_global[weak_user_idx_local])

            if group: # اگر گروه خالی نباشد
                 noma_groups.append(group)

        # --- مرحله تطبیق زیرحامل (Subcarrier Matching) ---
        available_rbs = list(range(K)) # لیست RB های موجود
        assigned_rbs_mask = np.zeros(K, dtype=bool)

        if not noma_groups:
             print(f"  Warning: No NOMA groups formed for UAV {i_uav}")
             continue

        # محاسبه تداخل بالقوه برای هر گروه روی هر RB موجود
        group_interference = np.full((len(noma_groups), K), np.inf)

        for g_idx, group in enumerate(noma_groups):
            if not group: continue
            # پیدا کردن کاربر با قوی‌ترین بهره کانال *روی هر RB* در این گروه
            # (توجه: مرتب‌سازی اولیه بر اساس میانگین بود)
            group_gains_per_rb = g_uav_v2i[i_uav][:, :, np.newaxis][group, :] # Shape: (len(group), K)
            strongest_user_in_group_idx = group[np.argmax(np.max(group_gains_per_rb, axis=1))] # Index of user strongest on *some* RB

            for k_rb in available_rbs:
                 if not assigned_rbs_mask[k_rb]: # اگر RB هنوز تخصیص نیافته
                     # محاسبه حداکثر تداخل NOMA روی این RB برای این گروه (Eq. 17)
                     # تداخل روی کاربر قوی (i_z') از سایر کاربران (i >= i')
                     # نیاز به مرتب‌سازی کاربران گروه بر اساس بهره روی این RB خاص (k_rb)
                     group_gains_on_k = {user_idx: g_uav_v2i[i_uav, user_idx, k_rb] for user_idx in group}
                     sorted_group_on_k = sorted(group, key=lambda x: group_gains_on_k[x], reverse=True)

                     max_interference_on_k = 0
                     if sorted_group_on_k:
                         strongest_user_idx = sorted_group_on_k[0]
                         # تداخل از تمام کاربران دیگر گروه روی کاربر قوی
                         for other_user_idx in sorted_group_on_k[1:]:
                             # استفاده از توان تخمینی کاربر دیگر
                             power_other = p_alloc_estimate[i_uav, other_user_idx, k_rb]
                             # بهره کانال کاربر دیگر به پهپاد روی این RB
                             gain_other = g_uav_v2i[i_uav, other_user_idx, k_rb]
                             max_interference_on_k += power_other * gain_other

                     group_interference[g_idx, k_rb] = max_interference_on_k


        # تخصیص RB با کمترین تداخل به هر گروه به صورت حریصانه
        groups_to_assign = list(range(len(noma_groups)))
        num_assigned = 0

        while num_assigned < len(noma_groups) and np.any(~assigned_rbs_mask):
             # پیدا کردن بهترین جفت (گروه، RB) با کمترین تداخل در بین گزینه‌های باقی‌مانده
             min_interference = np.inf
             best_g_idx = -1
             best_k_rb = -1

             for g_idx in groups_to_assign:
                  valid_interferences = group_interference[g_idx, ~assigned_rbs_mask]
                  if valid_interferences.size > 0:
                       current_min_k_idx_local = np.argmin(valid_interferences)
                       current_min_interference = valid_interferences[current_min_k_idx_local]
                       # پیدا کردن ایندکس اصلی RB
                       current_min_k_rb = np.where(~assigned_rbs_mask)[0][current_min_k_idx_local]

                       if current_min_interference < min_interference:
                            min_interference = current_min_interference
                            best_g_idx = g_idx
                            best_k_rb = current_min_k_rb

             if best_g_idx != -1 and best_k_rb != -1:
                 # تخصیص RB به گروه
                 assigned_rb = best_k_rb
                 assigned_group_idx = best_g_idx
                 assigned_group = noma_groups[assigned_group_idx]

                 #print(f"    Assigning RB {assigned_rb} to Group {assigned_group_idx} (Users: {assigned_group}) with interference {min_interference:.2e}")

                 # ثبت تخصیص در ماتریس RB_parameter
                 for user_idx in assigned_group:
                      RB_parameter[i_uav, user_idx, assigned_rb] = 1

                 # حذف گروه و RB از لیست‌های موجود
                 groups_to_assign.remove(assigned_group_idx)
                 assigned_rbs_mask[assigned_rb] = True
                 num_assigned += 1
                 # بی‌نهایت کردن ستون RB تخصیص یافته برای جلوگیری از انتخاب مجدد
                 group_interference[:, assigned_rb] = np.inf
             else:
                 # هیچ تخصیص ممکنی باقی نمانده
                 break

        if num_assigned < len(noma_groups):
            print(f"  Warning: Could not assign RBs to {len(noma_groups) - num_assigned} NOMA groups for UAV {i_uav}.")


    return RB_parameter