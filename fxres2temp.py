import numpy as np

"""
This code is based on methodologies first made available by Samer Naif
in relevance to the following publication:
Naif, S. (2018). An upper bound on the electrical conductivity of hydrated 
oceanic mantle at the onset of dehydration melting. 
Earth and Planetary Science Letters, 482, 357-366. 
https://doi.org/10.1016/j.epsl.2017.11.024
"""


def depth2press(z, rho=3.35e3, GPa=True):
    '''
    This function converts depths (in meters) to pressure (in Pa).

    Gauge pressure assumed. 0 Pa at surface since datum selected at surface.
    Assume constant bulk density of upper mantle.
    Shallow depths (crustal) will be overestimated.
    If interested in a more accurate conversion for both crustal and mantle
    depths, must provide a depth dependent bulk density for the earth.
    P = g*rho*z --> basic equation

    Parameters:
        z - array or scalar of depths [m]
        rho - array or float of bulk densities. Default is 3.35e3 for upper
              mantle [kg/m^3]
        GPa - Boolean indicating whether want output to be in Pa (False)
              or GPa (True)

    Returns:
        p - array or scalar of pressures [Pa]

    '''

    g = 9.8067  # m/s^2 # gravitational acceleration
    p = g * rho * z  # pressure in Pa

    # if GPA
    if GPa:
        p = p * 1e-9

    return p


def compute_arrh(A, del_H, C, T):
    '''
    Computes the Arrhenius equation given a pre-exponential factor and
    activation enthalpy for a range of temperatures.

    params:
        A: pre-exponential factor [S/m]
        del_H: activation enthalpy [kJ or eV]
        C: Gas constant or Boltzmann constant (Note: depends on units)
        T: absolute temperature [Kelvin]

    returns:
        sig = electrical conductivity [S/m]
    '''

    sig = A * np.exp(-del_H / (C * T))

    return sig


def mphase_HS(sig, phi):
    '''
    Computes the Hashin-Shtrikman bounds given conductivity values and
    proportions for a given n-phase mineral mixture.

    params:
        sig: ((n, nT) matrix, n is number of phases in mineral mixture,
                     nT is number of temperature data points)
             conductivity values for each mineral phase
        phi: ((n, nT) matrix, n is number of phases in mineral mixture,
                     nT is number of temperature data points)
             modal proportions of each mineral phase

    returns:
        hs: ((2, nT) numpy array, nT is number of temperature data points)
            Hashin-Shtrikman upper and lower bounds computed
            at each temperature.
    '''
    n, nT = sig.shape

    sig_low = np.min(sig, axis=0)
    sig_high = np.max(sig, axis=0)

    low = np.zeros(nT)
    high = np.zeros(nT)

    for i in np.arange(0, n):
        low = low + (phi[i] / (sig[i] + 2 * sig_low))
        high = high + (phi[i] / (sig[i] + 2 * sig_high))

    low = 1.0 / low
    high = 1.0 / high
    low = low - 2 * sig_low
    high = high - 2 * sig_high

    hs = np.zeros((2, sig.shape[1]))
    hs[0] = low
    hs[1] = high

    return hs


def computeSEO3QFM(T, P=1e5):
    '''
    Computes conductivity for each temperature (T) using SEO3 (Constable, 2006)
    given fo2-QFM (quartz-fayalite-magnetite) buffer.

    params:
        T: temperature [deg C]
        P: pressure [Pa]

    returns:
        sigT: conductivities [S/m]

    fo2 buffer eq from Frost (1991; Ch1. in 'Oxide Minerals...')
    '''
    ######### Pressure-dependent fo2 buffers
    # define temperature of the alpha-beta quartz transition
    # T = 573 + 0.025*P (bars)
    # See caption in Table 1 of Frost (1991; Ch1. in 'Oxide Minerals...')

    P_bar = P * 1e-5  # convert Pa to bar
    T_ab = 573 + 0.025 * (P_bar)  # alpha-beta quartz transition temperature
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin

    # define fO2 buffer
    # check if temperature input is single value or vector of values
    if hasattr(T, "__len__"):
        idx_ab = T < T_ab

        temp_fo2 = np.zeros_like(T)

        # for temperatures lower than T_ab
        A = -26455.3
        B = 10.344
        C = 0.092
        temp_fo2[idx_ab] = A / (T_k[idx_ab]) + B + C * (P_bar - 1) / (T_k[idx_ab])

        # for temperatures higher than T_ab
        A = -25096.3
        B = 8.735
        C = 0.11
        temp_fo2[~idx_ab] = A / (T_k[~idx_ab]) + B + \
                            C * (P_bar - 1) / (T_k[~idx_ab])

    else:
        if T < T_ab:
            # for temperatures lower than T_ab
            A = -26455.3
            B = 10.344
            C = 0.092

        else:
            # for temperatures higher than T_ab
            A = -25096.3
            B = 8.735
            C = 0.11

        temp_fo2 = A / T_k + B + C * (P_bar - 1) / T_k

    fO2 = 10.0 ** temp_fo2

    # this is the SEO3 function from Constable (2006; GJI):

    e = 1.602176634e-19  # elementary charge
    k = 8.617333262e-5  # Boltzmann's constant [eV/K]
    kT = k * (T_k)
    bfe = (5.06e24) * np.exp((-0.357) / kT)
    bmg = (4.58e26) * np.exp((-0.752) / kT)
    ufe = (12.2e-6) * np.exp((-1.05) / kT)
    umg = (2.72e-6) * np.exp((-1.09) / kT)
    dfe = (3.33e24) * np.exp((-0.02) / kT) * fO2 ** (1 / 6)
    concFe = bfe + dfe
    dmg = (6.21e30) * np.exp((-1.83) / kT) * fO2 ** (1 / 6)
    concMg = bmg + dmg
    sigT = concFe * ufe * e + 2 * concMg * umg * e

    return sigT


def xu_ol(T, P=1e5):
    '''
    Compute the conductivity of (dry) olivine as a function of temperature.
    Based on Xu et al. (2000; JGR)

    params:
        T: temperature (deg C)
        P: pressure [Pa]

    returns:
        sig: electrical conductivity of olivine [S/m]
    '''
    R = 8.314462618  # gas constant in J/(K*mol)
    F = 96485  # Faraday constant 1eV = 96485 J/mol
    T_k = T + 273.15  # Temperature deg C --> Kelvin

    # Olivine parameters
    ol_sig0 = 490.0  # [S/m]
    ol_delh = 1.62  # [eV]
    V = 0.68e-6  # Activation volume [cubic meters/mol]

    pre_exp = ol_sig0
    exp_term = ol_delh * F + P * V
    sig = compute_arrh(pre_exp, exp_term, R, T_k)

    return sig


def gardes(T, w=0):
    '''
    Compute the conductivity of olivine as a function of temperature and water
    content.
    Based on Gardes et al. (2014; G^3)

    For dry olivine, simply set w to zero.

    params:
        T: temperature (deg C)
        w: olivine water content (wt ppm)

    returns:
        sig: electrical conductivity of olivine [S/m]
    '''
    R = 8.314462618e-3  # gas constant in kJ/(K*mol)
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin

    A_vac = 10 ** (5.07)  # [S/m]
    H_vac = 239  # [kJ/mol]

    A_pol = 10 ** (2.34)  # [S/m]
    H_pol = 144  # [kJ/mol]

    A_w = 10 ** (-1.37)  # [S/m/wt ppm]
    a = 1.79  # [kJ/mol/wt ppm**(1/3)]
    H_w = 89  # [kJ/mol]

    sig_vac = compute_arrh(A_vac, H_vac, R, T_k)
    sig_pol = compute_arrh(A_pol, H_pol, R, T_k)

    pre_exp = A_w * w
    exp_term = H_w - a * (w ** (1 / 3))
    sig_w = compute_arrh(pre_exp, exp_term, R, T_k)

    sig = sig_vac + sig_pol + sig_w

    return sig


def dai_ol(T, P=1e5, w=0):
    '''
    Compute the conductivity of olivine as a function of temperature and water
    content.
    Based on Dai & Karato (2014; EPSL)

    For dry olivine, simply set w to zero.

    params:
        T: temperature (deg C)
        P: pressure (Pa)
        w: olivine water content (wt ppm)

    returns:
        sig: electrical conductivity of olivine [S/m]
    '''
    R = 8.314462618e-3  # gas constant in kJ/(K*mol)
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin
    Cw = 460  # wt ppm
    r = 1

    sig_dry = computeSEO3QFM(T, P)  # assume dry olivine conductivity by SEO3

    # values from Dai & Karato (2014; EPSL) Table 1
    A_w1 = 10 ** (0.48)  # [S/m]
    H_w1 = 74  # [kJ/mol]

    A_w2 = 10 ** (2.84)  # [S/m]
    H_w2 = 115  # [kJ/mol]

    sig_w1 = compute_arrh(A_w1, H_w1, R, T_k)
    sig_w2 = compute_arrh(A_w2, H_w2, R, T_k)
    sig_w = ((w / Cw) ** (r)) * (sig_w1 + sig_w2)
    sig = sig_dry + sig_w

    return sig


def wang(T, w=0):
    '''
    Compute the conductivity of olivine as a function of temperature and water
    content.
    Based on Wang et al. (2006; Nature)

    For dry olivine, simply set w to zero.

    params:
        T: temperature (deg C)
        w: olivine water content (wt ppm)

    returns:
        sig: electrical conductivity of olivine [S/m]
    '''
    R = 8.314462618e-3  # gas constant in kJ/(K*mol)
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin
    r = 0.62  # water content exponent

    w = w / 1e4  # convert water content from wt ppm to wt%

    A_d = 10 ** 2.4  # [S/m]
    H_d = 154  # [kJ/mol]

    A_w = 10 ** 3  # [S/m]
    H_w = 87  # [kJ/mol]

    sig_d = compute_arrh(A_d, H_d, R, T_k)

    pre_exp = A_w * (w ** r)
    sig_w = compute_arrh(pre_exp, H_w, R, T_k)

    sig = sig_d + sig_w

    return sig


def jones(T, w=0):
    '''
    Compute the conductivity of olivine as a function of temperature and water
    content.
    Based on Jones et al. (2012; G^3)
    Dry conductivity model from Yoshino et al. (2009; EPSL)

    For dry olivine, simply set w to zero.

    params:
        T: temperature (deg C)
        w: olivine water content (wt ppm)

    returns:
        sig: electrical conductivity of olivine [S/m]
    '''
    k = 8.617333262e-5  # Boltzmann constant [eV/K]
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin
    r = 0.86  # power term

    w = w / 1e4  # convert water content from wt ppm to wt%

    A_vac = 10 ** 4.73  # [S/m]
    H_vac = 2.31  # [eV]

    A_pol = 10 ** 2.98  # [S/m]
    H_pol = 1.71  # [eV]

    A_w = 10 ** 3.05  # [S/m]
    a = 0.09  #
    H_w = 0.91  # [eV]

    sig_vac = compute_arrh(A_vac, H_vac, k, T_k)
    sig_pol = compute_arrh(A_pol, H_pol, k, T_k)

    pre_exp = A_w * (w ** r)
    exp_term = H_w - a * (w ** (1 / 3))
    sig_w = compute_arrh(pre_exp, exp_term, k, T_k)

    sig = sig_vac + sig_pol + sig_w

    return sig


def yosh(T, w=0):
    '''
    Compute the conductivity of olivine as a function of temperature and water
    content.
    Based on Yoshino et al. (2009; EPSL)

    For dry olivine, simply set w to zero.

    params:
        T: temperature (deg C)
        w: olivine water content (wt ppm)

    returns:
        sig: electrical conductivity of olivine [S/m]
    '''
    k = 8.617333262e-5  # Boltzmann constant [eV/K]
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin

    w = w / 1e4  # convert water content from wt ppm to wt%

    A_vac = 10 ** 4.73  # [S/m]
    H_vac = 2.31  # [eV]

    A_pol = 10 ** 2.98  # [S/m]
    H_pol = 1.71  # [eV]

    A_w = 10 ** 1.90  # [S/m]
    a = 0.16  #
    H_w = 0.92  # [eV]

    sig_vac = compute_arrh(A_vac, H_vac, k, T_k)
    sig_pol = compute_arrh(A_pol, H_pol, k, T_k)

    pre_exp = A_w * w
    exp_term = H_w - a * (w ** (1 / 3))
    sig_w = compute_arrh(pre_exp, exp_term, k, T_k)

    sig = sig_vac + sig_pol + sig_w

    return sig


def poe(T, w=0):
    '''
    Compute the conductivity of olivine as a function of temperature and water
    content.
    Compute the geometric mean of three components.
    Based on Poe et al. (2010; PEPI).

    For dry olivine, simply set w to zero.

    params:
        T: temperature (deg C)
        w: olivine water content (wt ppm)

    returns:
        sig: electrical conductivity of olivine [S/m]
    '''
    k = 8.617333262e-5  # Boltzmann constant [eV/K]
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin

    w = w / 1e4  # convert water content from wt ppm to wt%

    A_pol_100 = 334  # [S/m]
    H_pol_100 = 1.46  # [eV]

    A_pol_010 = 13.8  # [S/m]
    H_pol_010 = 1.12  # [eV]

    A_pol_001 = 99  # [S/m]
    H_pol_001 = 1.29  # [eV]

    sig_d_100 = compute_arrh(A_pol_100, H_pol_100, k, T_k)
    sig_d_010 = compute_arrh(A_pol_010, H_pol_010, k, T_k)
    sig_d_001 = compute_arrh(A_pol_001, H_pol_001, k, T_k)

    sig_d = (sig_d_100 * sig_d_010 * sig_d_001) ** (1 / 3)

    A_w_100 = 10 ** 2.59  # [S/m]
    a_w_100 = 1.18  #
    H_w_100 = 1.26  # [eV]

    A_w_010 = 10 ** 3.46  # [S/m]
    a_w_010 = 1.43  #
    H_w_010 = 1.5  # [eV]

    A_w_001 = 10 ** 1.02  # [S/m]
    a_w_001 = 0.7  #
    H_w_001 = 0.812  # [eV]

    pre_exp_100 = A_w_100 * w
    exp_term_100 = H_w_100 - a_w_100 * (w ** (1 / 3))
    sig_w_100 = compute_arrh(pre_exp_100, exp_term_100, k, T_k)

    pre_exp_010 = A_w_010 * w
    exp_term_010 = H_w_010 - a_w_010 * (w ** (1 / 3))
    sig_w_010 = compute_arrh(pre_exp_010, exp_term_010, k, T_k)

    pre_exp_001 = A_w_001 * w
    exp_term_001 = H_w_001 - a_w_001 * (w ** (1 / 3))
    sig_w_001 = compute_arrh(pre_exp_001, exp_term_001, k, T_k)

    sig_w = (sig_w_100 * sig_w_010 * sig_w_001) ** (1 / 3)

    sig = sig_d + sig_w

    return sig


def zhang_opx(T, w=0):
    '''
    Compute the conductivity of orthopyroxene as a function of temperature
    and water content.

    Based on Zhang et al. (2012; EPSL).

    For dry opx, simply set w to zero.

    params:
        T: temperature (deg C)
        w: opx water content (wt ppm)

    returns:
        sig: electrical conductivity of opx [S/m]
    '''
    k = 8.617333262e-5  # Boltzmann constant [eV/K]
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin

    w = w / 1e4  # convert water content from wt ppm to wt%

    A_d = 10 ** 3.99  # [S/m]
    H_d = 1.88  # [eV]

    sig_d = compute_arrh(A_d, H_d, k, T_k)

    A_w = 10 ** 2.58  # [S/m]
    a = 0.08  #
    H_w = 0.84  # [eV]

    pre_exp = A_w * w
    exp_term = H_w - a * (w ** (1 / 3))
    sig_w = compute_arrh(pre_exp, exp_term, k, T_k)

    sig = sig_d + sig_w

    return sig


def dai_opx(T, w=0):
    '''
    Compute the conductivity of orthopyroxene as a function of temperature
    and water content.

    Based on Dai & Karato (2009; ProcJpnAcadSer).

    For dry opx, simply set w to zero.

    params:
        T: temperature (deg C)
        w: opx water content (wt ppm)

    returns:
        sig: electrical conductivity of opx [S/m]
    '''
    R = 8.314462618e-3  # gas constant in kJ/(K*mol)
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin
    w = w / 1e4  # convert water content from wt ppm to wt%

    A_d = 10 ** 2.4  # [S/m]
    H_d = 147  # [kJ/mol]
    sig_d = compute_arrh(A_d, H_d, R, T_k)

    A_w = 10 ** 2.6  # [S/m]
    H_w = 82  # [kJ/mol]
    r = 0.62
    pre_exp = A_w * (w ** r)
    sig_w = compute_arrh(pre_exp, H_w, R, T_k)

    sig = sig_d + sig_w

    return sig


def xu_opx(T):
    '''
    Compute the conductivity of orthopyroxene as a function of temperature.
    Based on Xu et al. (2000; JGR), Xu & Shankland (1999; GRL)

    params:
        T: temperature (deg C)

    returns:
        sig: electrical conductivity of opx [S/m]

    '''
    k = 8.617333262e-5  # Boltzmann constant [eV/K]
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin

    # opx parameters
    opx_sig0 = 5248  # [S/m]
    opx_delh = 1.80  # [eV]

    pre_exp = opx_sig0
    exp_term = opx_delh
    sig = compute_arrh(pre_exp, exp_term, k, T_k)

    return sig


def xu_cpx(T):
    '''
    Compute the conductivity of clinopyroxene as a function of temperature.
    Based on Xu et al. (2000; JGR), Xu & Shankland (1999; GRL)

    params:
        T: temperature (deg C)

    returns:
        sig: electrical conductivity of cpx [S/m]

    '''
    k = 8.617333262e-5  # Boltzmann constant [eV/K]
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin

    # cpx parameters
    cpx_sig0 = 1778  # [S/m]
    cpx_delh = 1.87  # [eV]

    pre_exp = cpx_sig0
    exp_term = cpx_delh
    sig = compute_arrh(pre_exp, exp_term, k, T_k)

    return sig


def liu_cpx(T, w=0):
    '''
    Compute the conductivity of clinopyroxene as a function of temperature.
    Based on Liu et al., (2019; Contr.Min.Petr.).

    params:
        T: temperature (deg C)
        w: cpx water content (wt ppm)

    returns:
        sig: electrical conductivity of cpx [S/m]

    '''
    R = 8.314462618e-3  # gas constant in kJ/(K*mol)
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin

    # cpx parameters
    A = 10 ** (3.51)  # [S/m]
    H = 82  # [kJ/mol]
    r = 1.10

    pre_exp = A * (w ** r)
    exp_term = H
    sig = compute_arrh(pre_exp, exp_term, R, T_k)

    return sig


def dai_gt_2009(T, P=1e5, w=0):
    '''
    Compute the conductivity of garnet as a function of temperature .
    Based on Dai & Karato (2009; PEPI), Dai et al., (2020; Materials)

    params:
        T: temperature (deg C)
        P: pressure (Pa)
        w: gt water content (wt ppm)

    returns:
        sig: electrical conductivity of gt [S/m]

    '''
    R = 8.314462618  # gas constant in J/(K*mol)
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin
    w = w / 1e4  # convert water content from wt ppm to wt%
    P_gpa = P * 1e-9  # convert Pa to GPa

    # gt parameters
    A_0 = 1036  # [S/m]
    B = 0.044  # [1/GPa]
    A_fe = A_0 * (1 - B * P_gpa)  # [S/m]
    E_fe = 128e3  # [J/mol]
    V_fe = 2.5e-6  # [cubic meters / mol]

    pre_exp = A_fe
    exp_term = E_fe + P * (V_fe)
    sig_fe = compute_arrh(pre_exp, exp_term, R, T_k)

    A_h = 1950  # [S/m]
    E_h = 70e3  # [J/mol]
    V_h = -0.57e-6  # [cubic meters / mol]
    r = 0.63

    pre_exp = A_h * (w ** r)  # [S/m]
    exp_term = E_h + P * (V_h)  # [J/mol]
    sig_h = compute_arrh(pre_exp, exp_term, R, T_k)

    sig = sig_fe + sig_h

    return sig


def dai_gt_dry_2012(T):
    '''
    Compute the conductivity of garnet as a function of temperature .
    Based on Dai et al., (2012; Contr.Min.Petr.),
    Dai et al., (2020; Materials).
    This function computes the conductivity of "dry" garnet only.

    params:
        T: temperature (deg C)

    returns:
        sig: electrical conductivity of gt [S/m]

    '''
    R = 8.314462618  # gas constant in J/(K*mol)
    F = 96485  # Faraday constant 1eV = 96485 J/mol
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin

    # gt parameters
    A = 10 ** (2.6918)  # [S/m]
    H = 1.37  # [eV]

    pre_exp = A  # [S/m]
    exp_term = H * F  # [J/mol]
    sig = compute_arrh(pre_exp, exp_term, R, T_k)

    return sig


def dai_gt_2013(T, P=1e5):
    '''
    Compute the conductivity of garnet as a function of temperature .
    Based on Dai et al., (2013; Tectonophysics),
    Dai et al., (2020; Materials).

    params:
        T: temperature (deg C)
        P: pressure (Pa)

    returns:
        sig: electrical conductivity of gt [S/m]

    '''
    R = 8.314462618  # gas constant in J/(K*mol)
    F = 96485  # Faraday constant 1eV = 96485 J/mol
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin

    # gt parameters
    log_A = (3.11 + 3.06 + 3.04) / 3  # log[S/m]
    A = 10 ** (log_A)
    U = 1.29  # [eV]
    V = 2.01e-6  # [cubic meters / mol]

    pre_exp = A  # [S/m]
    exp_term = U * F + P * V  # [J/mol]
    sig = compute_arrh(pre_exp, exp_term, R, T_k)

    return sig


def li_phl(T):
    '''
    Compute the conductivity of phlogopite as a function of temperature .
    Based on Li et al., (2016; Contr.Min.Petr.)

    params:
        T: temperature (deg C)

    returns:
        sig: electrical conductivity of phlogopite [S/m]

    '''
    R = 8.314462618e-3  # gas constant in kJ/(K*mol)
    T_k = T + 273.15  # convert temperatures from deg C to Kelvin

    # phl parameters
    A = 10 ** (8.22)  # [S/m]
    H = 172  # [kJ/mol]

    sig = compute_arrh(A, H, R, T_k)

    return sig
