from fxres2temp import *

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from cycler import cycler
from scipy.interpolate import interp1d

# Get the default color cycle
default_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

# Set the color cycle to start from the second color
plt.rcParams['axes.prop_cycle'] = cycler(color=default_colors[1:] + [default_colors[0]])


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

    params:
        z: depths [m]
        T: temperatures [deg C]
        w_t: bulk water content [wt ppm] (default: 0)
        Pol: olivine modal fraction
        Popx: orthopyroxene modal fraction
        Pcpx: clinopyroxene modal fraction
        ol_model: olivine empirical conductivity model (default: 'gardes')
        opx_model: opx empirical conductivity model (default: 'zhang_yosh_opx')
        cpx_model: cpx empirical conductivity model (default: 'xu_cpx')
        gt_model: gt empiral conductivity model (default: 'dai_gt_2009')
        phl_model: phl empirical conductivity model (default: 'li_phl')
        res: indicator for output to be resistivity (True) or
             conductivity (False) (default: True)

    returns:
        sig_ol: (numpy array) conductivities of olivine [S/m]
        sig_opx: (numpy array) conductivities of opx [S/m]
        sig_cpx: (numpy array) conductivities of cpx [S/m]
        sig_gt: (numpy array) conductivities of gt [S/m]
        sig_phl: (numpy array) conductivities of phl [S/m]
        hs: ((2, nT) numpy array, where nT is number of temperature data points)
            Hashin-Shtrikman upper and lower bounds computed at each temperature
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
    print("w_ol: ", w_ol)
    print("w_ol*Pol: ", w_ol * Pol)
    print("w_cpx: ", w_cpx)
    print("w_cpx*Pcpx: ", w_cpx * Pcpx)
    print("w_opx: ", w_opx)
    print("w_opx*Popx: ", w_opx * Popx)
    print("sum of all water: ", w_ol * Pol + w_cpx * Pcpx + w_opx * Popx)

    # select olivine conductivity model
    if ol_model == 'gardes':
        sig_ol = gardes(T, w_ol)
    elif ol_model == 'seo3':
        sig_ol = computeSEO3QFM(T, P)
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
        sig_opx = dai_opx(T, w_opx)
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

    phi = np.array([phi_0, phi_1, phi_2])

    hs = mphase_HS(sig, phi)

    if res:
        sig_ol = 1.0 / sig_ol
        sig_opx = 1.0 / sig_opx
        sig_cpx = 1.0 / sig_cpx
        hs = 1.0 / hs

    result = [sig_ol, sig_opx, sig_cpx, hs]

    return result

z = 80e3
temps = np.arange(500, 1.9e3, 1)

_, _, _, hs = mantle_cond(z, temps, w_tot=50, ol_model='gardes', # gardes, wang, jones, dai
                          opx_model='zhang_opx', # zhang, dai
                          cpx_model='liu_cpx',
                          Pol=0.6, Popx=0.25, Pcpx=0.15)
hs_low_50, hs_high_50 = hs

_, _, _, hs = mantle_cond(z, temps, w_tot=100, ol_model='gardes', # gardes, wang, jones, dai
                          opx_model='zhang_opx', # zhang, dai
                          cpx_model='liu_cpx',
                          Pol=0.6, Popx=0.25, Pcpx=0.15)
hs_low_100, hs_high_100 = hs

_, _, _, hs = mantle_cond(z, temps, w_tot=200, ol_model='gardes', # gardes, wang, jones, dai
                          opx_model='zhang_opx', # zhang, dai
                          cpx_model='liu_cpx',
                          Pol=0.6, Popx=0.25, Pcpx=0.15)
hs_low_200, hs_high_200 = hs

_, _, _, hs = mantle_cond(z, temps, w_tot=300, ol_model='gardes', # gardes, wang, jones, dai
                          opx_model='zhang_opx', # zhang, dai
                          cpx_model='liu_cpx',
                          Pol=0.6, Popx=0.25, Pcpx=0.15)
hs_low_300, hs_high_300 = hs

_, _, _, hs = mantle_cond(z, temps, w_tot=400, ol_model='gardes', # gardes, wang, jones, dai
                          opx_model='zhang_opx', # zhang, dai
                          cpx_model='liu_cpx',
                          Pol=0.6, Popx=0.25, Pcpx=0.15)
hs_low_400, hs_high_400 = hs

_, _, _, hs = mantle_cond(z, temps, w_tot=500, ol_model='gardes', # gardes, wang, jones, dai
                          opx_model='zhang_opx', # zhang, dai
                          cpx_model='liu_cpx',
                          Pol=0.6, Popx=0.25, Pcpx=0.15)
hs_low_500, hs_high_500 = hs



plt.figure(figsize=(7,5))

plt.plot(hs_low_50, temps, linewidth=2, ls='--', label='50 ppm')
plt.plot(hs_low_100, temps, linewidth=2, ls='--', label='100 ppm')
plt.plot(hs_low_200, temps, linewidth=2, ls='--', label='200 ppm')
plt.plot(hs_low_300, temps, linewidth=2, ls='--', label='300 ppm')
plt.plot(hs_low_400, temps, linewidth=2, ls='--', label='400 ppm')
plt.plot(hs_low_500, temps, linewidth=2, ls='--', label='500 ppm')

ax = plt.gca()

plt.xscale('log')
ax.invert_yaxis()
ax.invert_xaxis()
ax.set_ylabel(r'Temperature ($^{\circ}$C)', size=18, labelpad=1)
ax.set_xlabel(r'Resistivity ($\Omega$m)', size=18, labelpad=1)
ax.tick_params(length=5, width=1, labelsize=16)

interp_func_50 = interp1d(hs_low_50, temps, kind='linear', fill_value="extrapolate")
interp_func_500 = interp1d(hs_low_500, temps, kind='linear', fill_value="extrapolate")

# Define the x position (temp_x) where the rectangle should end
test_res = 5
# Define the y-values for the rectangle (from hs_high_50 to hs_high_500)
y_min = interp_func_50(test_res)  # The bottom of the rectangle (hs_high_50)
y_max = interp_func_500(test_res)   # The top of the rectangle (hs_high_500)

# Define the rectangle's x-dimension
x_left = ax.get_xlim()[0]  # Leftmost x-coordinate (because the x-axis is inverted)
x_right = test_res  # Right edge of the rectangle at temp_x

# Plot the rectangle (use log scale for x-values)
rect = patches.Rectangle((x_right, y_min), x_left - x_right, y_max - y_min,
                         linewidth=1, edgecolor='k', facecolor=default_colors[0],
                         alpha=0.3, transform=ax.transData)
ax.add_patch(rect)

y_max_relative = (y_max - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max_relative, c='k')

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res+np.log(2), y_max-20, text_coords, fontsize=12)

# Define the x position (temp_x) where the rectangle should end
test_res = 10
# Define the y-values for the rectangle (from hs_high_50 to hs_high_500)
y_min = interp_func_50(test_res)  # The bottom of the rectangle (hs_high_50)
y_max = interp_func_500(test_res)   # The top of the rectangle (hs_high_500)

# Define the rectangle's x-dimension
x_left = ax.get_xlim()[0]  # Leftmost x-coordinate (because the x-axis is inverted)
x_right = test_res  # Right edge of the rectangle at temp_x

# Plot the rectangle (use log scale for x-values)
rect = patches.Rectangle((x_right, y_min), x_left - x_right, y_max - y_min,
                         linewidth=1, edgecolor='k', facecolor=default_colors[1],
                         alpha=0.3, transform=ax.transData)
ax.add_patch(rect)

y_max_relative = (y_max - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max_relative, c='k')

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res+np.log(2), y_max-20, text_coords, fontsize=12)

# Define the x position (temp_x) where the rectangle should end
test_res = 20
# Define the y-values for the rectangle (from hs_high_50 to hs_high_500)
y_min = interp_func_50(test_res)  # The bottom of the rectangle (hs_high_50)
y_max = interp_func_500(test_res)   # The top of the rectangle (hs_high_500)

# Define the rectangle's x-dimension
x_left = ax.get_xlim()[0]  # Leftmost x-coordinate (because the x-axis is inverted)
x_right = test_res  # Right edge of the rectangle at temp_x

# Plot the rectangle (use log scale for x-values)
rect = patches.Rectangle((x_right, y_min), x_left - x_right, y_max - y_min,
                         linewidth=1, edgecolor='k', facecolor=default_colors[2],
                         alpha=0.3, transform=ax.transData)
ax.add_patch(rect)

y_max_relative = (y_max - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max_relative, c='k')

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res+np.log(2), y_max-20, text_coords, fontsize=12)

# Define the x position (temp_x) where the rectangle should end
test_res = 200
# Define the y-values for the rectangle (from hs_high_50 to hs_high_500)
y_min = interp_func_50(test_res)  # The bottom of the rectangle (hs_high_50)
y_max = interp_func_500(test_res)   # The top of the rectangle (hs_high_500)

# Define the rectangle's x-dimension
x_left = ax.get_xlim()[0]  # Leftmost x-coordinate (because the x-axis is inverted)
x_right = test_res  # Right edge of the rectangle at temp_x

# Plot the rectangle (use log scale for x-values)
rect = patches.Rectangle((x_right, y_min), x_left - x_right, y_max - y_min,
                         linewidth=1, edgecolor='k', facecolor=default_colors[3],
                         alpha=0.3, transform=ax.transData)
ax.add_patch(rect)

y_max_relative = (y_max - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max_relative, c='k')

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res+np.log(2), y_max-20, text_coords, fontsize=12)

# Define the x position (temp_x) where the rectangle should end
test_res = 700
# Define the y-values for the rectangle (from hs_high_50 to hs_high_500)
y_min = interp_func_50(test_res)  # The bottom of the rectangle (hs_high_50)
y_max = interp_func_500(test_res)   # The top of the rectangle (hs_high_500)

# Define the rectangle's x-dimension
x_left = ax.get_xlim()[0]  # Leftmost x-coordinate (because the x-axis is inverted)
x_right = test_res  # Right edge of the rectangle at temp_x

# Plot the rectangle (use log scale for x-values)
rect = patches.Rectangle((x_right, y_min), x_left - x_right, y_max - y_min,
                         linewidth=1, edgecolor='k', facecolor=default_colors[4],
                         alpha=0.3, transform=ax.transData)
ax.add_patch(rect)

y_max_relative = (y_max - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max_relative, c='k')

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res+np.log(2), y_max-20, text_coords, fontsize=12)

# Add the legend and show the plot
plt.legend(fontsize=11)

plt.show()

