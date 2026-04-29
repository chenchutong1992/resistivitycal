from fxres2temp import *

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d


# define auxiliary function

def mantle_cond(z, T, w_ol=0, w_opx=0, w_cpx=0, w_gt=0,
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
        w_ol: olivine water content [wt ppm] (default: 0)
        w_opx: opx water content [wt ppm] (default: 0)
        w_cpx: cpx water content [wt ppm] (default: 0)
        w_gt: gt water content [wt ppm] (default: 0)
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
                         'Please select among the following: [xu_cpx, yang_cpx]')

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

# define depths and temperatures for empirical resistivity models
z = 80e3
temps = np.arange(800, 2e3, 1)

_, _, _, hs = mantle_cond(z, temps, ol_model='gardes',
                          opx_model='zhang_opx',
                          cpx_model='xu_cpx',
                          Pol=0.6, Popx=0.25, Pcpx=0.15)

hs_low, hs_high = hs

# Assuming hs_high decreases with increasing temperature
interp_func = interp1d(hs_high, temps, kind='linear', fill_value="extrapolate")

plt.figure(figsize=(7,5))

plt.plot(hs_high, temps, linewidth=2, label='dry', c='r')
ax = plt.gca()

interp_func = interp1d(hs_high, temps, kind='linear', fill_value="extrapolate")

plt.xscale('log')
ax.invert_yaxis()
ax.invert_xaxis()
ax.set_ylabel(r'Temperature ($^{\circ}$C)', size=18)
ax.set_xlabel(r'Resistivity ($\Omega$m)', size=18)
ax.tick_params(length=5, width=1, labelsize=16)

test_res = 5
test_temp = interp_func(test_res)
y_max = (test_temp - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max, c='k')
x_max = 1 - (np.log(test_res) - np.log(ax.get_xlim()[1])) / (np.log(ax.get_xlim()[0]) - np.log(ax.get_xlim()[1]))
plt.axhline(test_temp, lw=1, ls='--', c='k', xmax=x_max)

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res-0.5, test_temp+10, text_coords, fontsize=10)

text_coords = rf"{test_temp:.0f}$^\circ$C"
ax.text(2e4, test_temp+55, text_coords, fontsize=10)

test_res = 10
test_temp = interp_func(test_res)
y_max = (test_temp - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max, c='k')
x_max = 1 - (np.log(test_res) - np.log(ax.get_xlim()[1])) / (np.log(ax.get_xlim()[0]) - np.log(ax.get_xlim()[1]))
plt.axhline(test_temp, lw=1, ls='--', c='k', xmax=x_max)

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res-1, test_temp+10, text_coords, fontsize=10)

text_coords = rf"{test_temp:.0f}$^\circ$C"
ax.text(2e4, test_temp+55, text_coords, fontsize=10)

test_res = 20
test_temp = interp_func(test_res)
y_max = (test_temp - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max, c='k')
x_max = 1 - (np.log(test_res) - np.log(ax.get_xlim()[1])) / (np.log(ax.get_xlim()[0]) - np.log(ax.get_xlim()[1]))
plt.axhline(test_temp, lw=1, ls='--', c='k', xmax=x_max)

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res-2.5, test_temp+10, text_coords, fontsize=10)

text_coords = rf"{test_temp:.0f}$^\circ$C"
ax.text(2e4, test_temp+55, text_coords, fontsize=10)

test_res = 200
test_temp = interp_func(test_res)
y_max = (test_temp - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max, c='k')
x_max = 1 - (np.log(test_res) - np.log(ax.get_xlim()[1])) / (np.log(ax.get_xlim()[0]) - np.log(ax.get_xlim()[1]))
plt.axhline(test_temp, lw=1, ls='--', c='k', xmax=x_max)

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res-30, test_temp+10, text_coords, fontsize=10)

text_coords = rf"{test_temp:.0f}$^\circ$C"
ax.text(2e4, test_temp+55, text_coords, fontsize=10)

test_res = 700
test_temp = interp_func(test_res)
y_max = (test_temp - ax.get_ylim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0])
plt.axvline(test_res, lw=1, ls='--', ymax=y_max, c='k')
x_max = 1 - (np.log(test_res) - np.log(ax.get_xlim()[1])) / (np.log(ax.get_xlim()[0]) - np.log(ax.get_xlim()[1]))
plt.axhline(test_temp, lw=1, ls='--', c='k', xmax=x_max)

text_coords = rf"{test_res:.0f} $\Omega$m"
ax.text(test_res-100, test_temp+10, text_coords, fontsize=10)

text_coords = rf"{test_temp:.0f}$^\circ$C"
ax.text(2e4, test_temp+55, text_coords, fontsize=10)

plt.legend(fontsize=12)

plt.show()