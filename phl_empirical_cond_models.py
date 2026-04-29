from fxres2temp import *

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.interpolate import interp1d

# Get the default color cycle
default_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']


# define auxiliary function

def mantle_cond(z, T, w_tot=0,
                Pol=None, Popx=None, Pcpx=None, Pgt=None, Pphl=None,
                ol_model='gardes', opx_model='zhang_yosh_opx',
                cpx_model='xu_cpx', gt_model=None,
                phl_model=None, res=True):
    '''
    Computes conductivities of olivine, orthopyroxene, clinopyroxene,
    garnet, and phlogopite, along with Hashin-Shtrikman
    bounds for bulk conductivity based on modal percentages of each mineral
    phase as functions of temperature and depth.
    计算橄榄石、斜方辉石、单斜辉石、石榴子石和金云母的电导率，
    并基于各矿物的模态比例（体积分数）计算整体电导率的
    Hashin-Shtrikman上下界，这些结果是温度和深度的函数。

    params:
        z: depths [m]
           深度（单位：米）
        T: temperatures [deg C]
           温度（单位：摄氏度）
        w_t: bulk water content [wt ppm] (default: 0)
             总含水量（单位：wt ppm，默认0）
        Pol: olivine modal fraction
             橄榄石的体积分数
        Popx: orthopyroxene modal fraction
              斜方辉石的体积分数
        Pcpx: clinopyroxene modal fraction
              单斜辉石的体积分数
        ol_model: olivine empirical conductivity model (default: 'gardes')
                  橄榄石电导率经验模型（默认：gardes）
        opx_model: opx empirical conductivity model (default: 'zhang_yosh_opx')
                   斜方辉石电导率经验模型（默认：zhang_yosh_opx）
        cpx_model: cpx empirical conductivity model (default: 'xu_cpx')
                   单斜辉石电导率经验模型（默认：xu_cpx）
        gt_model: gt empiral conductivity model (default: 'dai_gt_2009')
                  石榴子石电导率经验模型（默认：dai_gt_2009）
        phl_model: phl empirical conductivity model (default: 'li_phl')
                   金云母电导率经验模型（默认：li_phl）
        res: indicator for output to be resistivity (True) or
             conductivity (False) (default: True)
             输出类型标志：True表示输出电阻率，False表示输出电导率（默认True）

    returns:
        sig_ol: (numpy array) conductivities of olivine [S/m]
                橄榄石电导率（单位：S/m）
        sig_opx: (numpy array) conductivities of opx [S/m]
                 斜方辉石电导率
        sig_cpx: (numpy array) conductivities of cpx [S/m]
                 单斜辉石电导率
        sig_gt: (numpy array) conductivities of gt [S/m]
                石榴子石电导率
        sig_phl: (numpy array) conductivities of phl [S/m]
                 金云母电导率
        hs: ((2, nT) numpy array, where nT is number of temperature data points)
            Hashin-Shtrikman upper and lower bounds computed at each temperature
            Hashin-Shtrikman上下界（2×nT数组，nT为温度点数）
    '''
    # T = T + 273.15          # Temperature deg C --> Kelvin
    P = depth2press(z, GPa=False)  # convert depth (m) to pressure (Pa)
    P_gpa = depth2press(z, GPa=True)

    # Dry solidus from Hirschmann (2000; GGG)
    a = -5.1404654
    b = 132.899012
    c = 1120.66061
    T_dry = a * (P_gpa ** 2) + b * P_gpa + c  # in degrees Celsius
    T_dry += 273.15  # convert to Kelvin

    # Modal mineral fraction
    if Pol is None:
        Pol = 0.6

    if Popx is None:
        Popx = 0.25

    if Pcpx is None:
        Pcpx = 0.15

    if Pgt is None:
        Pgt = 0

    if Pphl is None:
        Pphl = 0

    # Aluminous component in opx
    if P_gpa <= 2.83:
        Xopx_AL = 0.032 + 0.056 * P_gpa  # eqn A8
    else:
        Xopx_AL = 0.4 - 0.2 * np.log(P_gpa)  # eqn A9

    # Aluminous component in cpx
    if P_gpa <= 2.6:
        Xcpx_AL = 0.067 + 0.03 * P_gpa  # eqn A5
    else:
        Xcpx_AL = 0.26 - 0.12 * np.log(P_gpa)  # eqn A6

    # Calcic component in opx
    Xopx_Ca = 0.074  # eqn A10

    # Calcic component in cpx
    Xcpx_Ca = 0.7 - 0.23 * np.log(P_gpa)  # eqn A7

    # Pressure-independent partition coefficients of olivine
    # from Hirschmann et al. (2009; PEPI)
    D_ol = 0.0017  # olivine
    # D_gt = 0.003    # garnet

    # Partition coefficients of pyroxenes from O'Leary et al. (2010; EPSL).
    # Reference to equations from their main text
    D_cpx = np.exp(-5 + 6.3 * Xcpx_AL - 1.2 * Xcpx_Ca + (1600 / T_dry))  # eqn 11
    D_opx = np.exp(-5.66 + 8.4 * Xopx_AL + 10 * Xopx_Ca)  # eqn 12

    # Partial partition coefficients
    Dp_ol = Pol * D_ol
    Dp_cpx = Pcpx * D_cpx
    Dp_opx = Popx * D_opx
    # Dp_gt = Xgt * D_gt

    # Combined partition coefficient of water for solid/melt
    D = Dp_ol + Dp_cpx + Dp_opx  # + Dp_gt

    w_ol = (w_tot * D_ol) / (Dp_ol + Dp_cpx + Dp_opx)
    w_cpx = w_ol * D_cpx / D_ol
    w_opx = w_ol * D_opx / D_ol

    # select olivine conductivity model
    if ol_model == 'gardes':
        sig_ol = gardes(T, w_ol)
    elif ol_model == 'seo3':
        # sig_ol = computeSEO3QFM(T, P)
        sig_ol = computeSEO3QFM(T)
    elif ol_model == 'xu_ol':
        sig_ol = xu_ol(T, P)
    elif ol_model == 'dai_ol':
        sig_ol = dai_ol(T, P, w_ol)
    elif ol_model == 'wang':
        sig_ol = wang(T, w_ol)
    elif ol_model == 'jones':
        sig_ol = jones(T, w_ol)
    elif ol_model == 'yosh':
        sig_ol = yosh(T, w_ol)
    elif ol_model == 'poe':
        sig_ol = poe(T, w_ol)
    else:
        raise ValueError('The olivine conductivity model is not valid. '
                         'Please select among the following: [gardes, seo3, '
                         'xu_ol, dai_ol, wang, jones, yosh, poe]')

    # select opx conductivity model
    if opx_model == 'zhang_opx':
        sig_opx = zhang_opx(T, w_opx)
    elif opx_model == 'dai_opx':
        sig_opx = dai_opx(T, w_ol)
    elif opx_model == 'xu_opx':
        sig_opx = xu_opx(T)
    else:
        raise ValueError('The orthopyroxene conductivity model is not valid. '
                         'Please select among the following: [zhang_opx, '
                         'dai_opx, xu_opx, zhang_yosh_opx]')

    # select cpx conductivity model
    if cpx_model == 'xu_cpx':
        sig_cpx = xu_cpx(T)
    elif cpx_model == 'liu_cpx':
        sig_cpx = liu_cpx(T, w_cpx)
    else:
        raise ValueError('The clinopyroxene conductivity model is not valid. '
                         'Please select among the following: [xu_cpx, yang_cpx, '
                         'liu_cpx]')

    # select gt conductivity model
    if gt_model == 'dai_gt_2009':
        sig_gt = dai_gt_2009(T, P, w_gt)
    elif gt_model == 'dai_gt_dry_2012':
        sig_gt = dai_gt_dry_2012(T)
    elif gt_model == 'dai_gt_2013':
        sig_gt = dai_gt_2013(T, P)
    elif gt_model is None:
        pass
    else:
        raise ValueError('The garnet conductivity model is not valid. '
                         'Please select among the following: [dai_gt_2009, '
                         'dai_gt_dry_2012, dai_gt_2013]')

    # select phl conductivity model
    if phl_model == 'li_phl':
        sig_phl = li_phl(T)
    elif phl_model is None:
        pass

    sig = np.array([sig_ol, sig_opx, sig_cpx])

    phi_0 = np.ones(sig_ol.shape) * Pol
    phi_1 = np.ones(sig_opx.shape) * Popx
    phi_2 = np.ones(sig_cpx.shape) * Pcpx
    phi_3 = np.ones(sig_phl.shape) * Pphl

    phi = np.array([phi_0, phi_1, phi_2, phi_3])

    hs = mphase_HS(sig, phi)

    if res:
        sig_ol = 1.0 / sig_ol
        sig_opx = 1.0 / sig_opx
        sig_cpx = 1.0 / sig_cpx
        sig_phl = 1.0 / sig_phl
        hs = 1.0 / hs

    result = [sig_ol, sig_opx, sig_cpx, sig_phl, hs]

    return result

z = 803
temps = np.arange(800, 2e3, 1)

Xphl = 0.05
Xol = 0.6*(1 - Xphl)
Xopx = 0.25*(1 - Xphl)
Xcpx = 0.15*(1 - Xphl)

_, _, _, _, hs = mantle_cond(z, temps, Pol=Xol, Popx=Xopx,
                             Pcpx=Xcpx, Pphl=Xphl,
                             ol_model='gardes',
                             opx_model='zhang_opx',
                             cpx_model='xu_cpx',
                             phl_model='li_phl')

hs_low_5, hs_high_5 = hs

Xphl = 0.10
Xol = 0.6*(1 - Xphl)
Xopx = 0.25*(1 - Xphl)
Xcpx = 0.15*(1 - Xphl)

_, _, _, _, hs = mantle_cond(z, temps, Pol=Xol, Popx=Xopx,
                             Pcpx=Xcpx, Pphl=Xphl,
                             ol_model='gardes',
                             opx_model='zhang_opx',
                             cpx_model='xu_cpx',
                             phl_model='li_phl')

hs_low_10, hs_high_10 = hs

Xphl = 0.15
Xol = 0.6*(1 - Xphl)
Xopx = 0.25*(1 - Xphl)
Xcpx = 0.15*(1 - Xphl)

_, _, _, _, hs = mantle_cond(z, temps, Pol=Xol, Popx=Xopx,
                             Pcpx=Xcpx, Pphl=Xphl,
                             ol_model='gardes',
                             opx_model='zhang_opx',
                             cpx_model='xu_cpx',
                             phl_model='li_phl')

hs_low_15, hs_high_15 = hs

Xphl = 0.20
Xol = 0.6*(1 - Xphl)
Xopx = 0.25*(1 - Xphl)
Xcpx = 0.15*(1 - Xphl)

_, _, _, _, hs = mantle_cond(z, temps, Pol=Xol, Popx=Xopx,
                             Pcpx=Xcpx, Pphl=Xphl,
                             ol_model='gardes',
                             opx_model='zhang_opx',
                             cpx_model='xu_cpx',
                             phl_model='li_phl')

hs_low_20, hs_high_20 = hs

Xphl = 0.25
Xol = 0.6*(1 - Xphl)
Xopx = 0.25*(1 - Xphl)
Xcpx = 0.15*(1 - Xphl)

_, _, _, _, hs = mantle_cond(z, temps, Pol=Xol, Popx=Xopx,
                             Pcpx=Xcpx, Pphl=Xphl,
                             ol_model='gardes',
                             opx_model='zhang_opx',
                             cpx_model='xu_cpx',
                             phl_model='li_phl')

hs_low_25, hs_high_25 = hs

Xphl = 0.30
Xol = 0.6*(1 - Xphl)
Xopx = 0.25*(1 - Xphl)
Xcpx = 0.15*(1 - Xphl)

_, _, _, _, hs = mantle_cond(z, temps, Pol=Xol, Popx=Xopx,
                             Pcpx=Xcpx, Pphl=Xphl,
                             ol_model='gardes',
                             opx_model='zhang_opx',
                             cpx_model='xu_cpx',
                             phl_model='li_phl')

hs_low_30, hs_high_30 = hs

# interpolation functions
interp_func_5 = interp1d(hs_high_5, temps, kind='linear', fill_value="extrapolate")
interp_func_10 = interp1d(hs_high_10, temps, kind='linear', fill_value="extrapolate")
interp_func_15 = interp1d(hs_high_15, temps, kind='linear', fill_value="extrapolate")
interp_func_20 = interp1d(hs_high_20, temps, kind='linear', fill_value="extrapolate")
interp_func_25 = interp1d(hs_high_25, temps, kind='linear', fill_value="extrapolate")
interp_func_30 = interp1d(hs_high_30, temps, kind='linear', fill_value="extrapolate")

plt.figure(figsize=(10,5))

plt.plot(hs_high_5, temps, linewidth=2, linestyle='--', label='5%')
plt.plot(hs_high_10, temps, linewidth=2, linestyle='--', label='10%')
plt.plot(hs_high_15, temps, linewidth=2, linestyle='--', label='15%')
plt.plot(hs_high_20, temps, linewidth=2, linestyle='--', label='20%')
plt.plot(hs_high_25, temps, linewidth=2, linestyle='--', label='25%')
plt.plot(hs_high_30, temps, linewidth=2, linestyle='--', label='30%')

ax = plt.gca()

plt.ylabel('Temperature (C)')
plt.xlabel('Resistivity')
plt.xscale('log')
ax.invert_yaxis()
ax.invert_xaxis()
ax.set_ylabel(r'Temperature ($^{\circ}$C)', size=18)
ax.set_xlabel(r'Resistivity ($\Omega$m)', size=18)
ax.tick_params(length=5, width=1, labelsize=14)

# Define the x position (temp_x) where the rectangle should end
test_res = 5
# Define the y-values for the rectangle (from hs_high_5 to hs_high_30)
y_min = interp_func_5(test_res)  # The bottom of the rectangle (hs_high_5)
y_max = interp_func_30(test_res)   # The top of the rectangle (hs_high_30)

# Define the rectangle's x-dimension
x_left = ax.get_xlim()[0]  # Leftmost x-coordinate (because the x-axis is inverted)
x_right = test_res  # Right edge of the rectangle at temp_x

# Plot the rectangle (use log scale for x-values)
rect = patches.Rectangle((x_right, y_min), x_left - x_right, y_max - y_min,
                         linewidth=1, edgecolor='k', facecolor=default_colors[6],
                         alpha=0.3, transform=ax.transData)
ax.add_patch(rect)

y_max_relative = (y_max - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max_relative, c='k')

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res+np.log(2), y_max-20, text_coords, fontsize=12)

# Define the x position (temp_x) where the rectangle should end
test_res = 10
# Define the y-values for the rectangle (from hs_high_5 to hs_high_30)
y_min = interp_func_5(test_res)  # The bottom of the rectangle (hs_high_5)
y_max = interp_func_30(test_res)   # The top of the rectangle (hs_high_30)

# Define the rectangle's x-dimension
x_left = ax.get_xlim()[0]  # Leftmost x-coordinate (because the x-axis is inverted)
x_right = test_res  # Right edge of the rectangle at temp_x

# Plot the rectangle (use log scale for x-values)
rect = patches.Rectangle((x_right, y_min), x_left - x_right, y_max - y_min,
                         linewidth=1, edgecolor='k', facecolor=default_colors[8],
                         alpha=0.3, transform=ax.transData)
ax.add_patch(rect)

y_max_relative = (y_max - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max_relative, c='k')

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res+np.log(2), y_max-20, text_coords, fontsize=12)

# Define the x position (temp_x) where the rectangle should end
test_res = 20
# Define the y-values for the rectangle (from hs_high_5 to hs_high_30)
y_min = interp_func_5(test_res)  # The bottom of the rectangle (hs_high_5)
y_max = interp_func_30(test_res)   # The top of the rectangle (hs_high_30)

# Define the rectangle's x-dimension
x_left = ax.get_xlim()[0]  # Leftmost x-coordinate (because the x-axis is inverted)
x_right = test_res  # Right edge of the rectangle at temp_x

# Plot the rectangle (use log scale for x-values)
rect = patches.Rectangle((x_right, y_min), x_left - x_right, y_max - y_min,
                         linewidth=1, edgecolor='k', facecolor=default_colors[7],
                         alpha=0.3, transform=ax.transData)
ax.add_patch(rect)

y_max_relative = (y_max - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max_relative, c='k')

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res+np.log(2), y_max-20, text_coords, fontsize=12)

plt.legend()

plt.show()

