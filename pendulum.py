"""
Energy equation:
    1/2 m R^2 theta_dot^2 + 1/2 p_phi^2 / (m R^2 sin^2 theta) + m g R cos(theta) = E
    =>  theta_dot = +/- sqrt( 2/(m R^2) * ( E - m g R cos(theta) - p_phi^2 / (2 m R^2 sin^2 theta) ) )
theta = pi  -->  pendulum hanging down at (0, 0, 0)
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Params:
    """meghdar avaliye tamamiye kamiat haro behesh midim
    forzen = true be in manast ke digar pass az ejra avaz nmishavad"""

    m: float = 1.0
    R: float = 1.0
    g: float = 9.81
    theta0: float = math.pi - 0.8
    theta_dot0: float = 0.0
    phi0: float = math.pi / 2
    phi_dot0: float = 1.5

    @property
    def p_phi(self):  # tarif tabe andaze harekat phi
        return self.m * self.R**2 * math.sin(self.theta0) ** 2 * self.phi_dot0

    @property
    def energy(self):  # tarif moadele energy
        s = math.sin(self.theta0)
        phi_energy = (
            0.5 * self.p_phi**2 / (self.m * self.R**2 * s**2) if s > 1e-9 else 0.0
        )
        return (
            0.5 * self.m * self.R**2 * self.theta_dot0**2
            + phi_energy
            + self.m * self.g * self.R * math.cos(self.theta0)
        )


def theta_dot_from_energy(p, theta, sign=1.0, E=None, p_phi=None):
    E = p.energy if E is None else E
    p_phi = p.p_phi if p_phi is None else p_phi
    s = math.sin(theta)
    phi_energy = (
        p_phi**2 / (2 * p.m * p.R**2 * s**2) if abs(s) > 1e-9 else 0.0
    )  # bi nahayat ro behemon nade
    radical = 2 / (p.m * p.R**2) * (E - p.m * p.g * p.R * math.cos(theta) - phi_energy)
    return (
        sign * math.sqrt(radical) if radical >= 0 else math.nan
    ), radical  # chon zir radical bayad mosbat shavad tabe sign in mozo ro sehat mibakhsad


def _deriv(p, th, w, p_phi):
    """ba komak ai"""
    s = math.sin(th)
    # moshtagh taghirat E ke barabar sefr ast va joda kardan thetadot
    # dar in ravesh taghirat thetadot ro hesab mikonim (acc = theta dot dot)
    if (
        abs(p_phi) > 1e-12 and abs(s) > 1e-9
    ):  # in haman masale nemodar ro matrah mikonad
        # jomle aval haman jomle i ast ke dar soraat haye ziad baes mishavad theta ziad shavad
        acc = p_phi**2 * math.cos(th) / (p.m**2 * p.R**4 * s**3) + p.g / p.R * s
        phi_dot = p_phi / (p.m * p.R**2 * s * s)
    else:  # avang sade
        acc = p.g / p.R * s
        phi_dot = 0.0
    return w, acc, phi_dot


def _rk4(p, y, h, p_phi):
    """ba komak ai
    raveshe runge-kota: be jaye yek shib, chahar shib migirim (k1 ta k4)
    va miangin vazni ro hesab mikonim, in kheyli daghigh tar az oyler ast"""
    th = y[0]
    w = y[1]
    ph = y[2]

    k1 = _deriv(p, th, w, p_phi)
    k2 = _deriv(p, th + h / 2 * k1[0], w + h / 2 * k1[1], p_phi)
    k3 = _deriv(p, th + h / 2 * k2[0], w + h / 2 * k2[1], p_phi)
    k4 = _deriv(p, th + h * k3[0], w + h * k3[1], p_phi)

    th_new = th + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
    w_new = w + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    ph_new = ph + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
    return th_new, w_new, ph_new


def g_force(p, th, w, phi_dot):
    """meghdar nero i ke be jesm vared mishe ya be estelah g(force)"""
    """ke haman kesheshe nakh baraye jerm m ast"""
    v2 = p.R**2 * (w**2 + math.sin(th) ** 2 * phi_dot**2)
    return (p.m * v2 / p.R - p.m * p.g * math.cos(th)) / (p.m * p.g)


def simulate(p, t_max=30.0, fps=60, substeps=20):
    """ba komak ai ye simulator
    theta_dot faghat az moadele energy hesab mishe.
    rk4 faghat baraye in ast ke jesm dar shabih saz harekat kone (theta(t) va phi(t))"""
    n = int(t_max * fps)  # tedad frame
    h = 1.0 / (fps * substeps)  # andaze har ghadam
    E = p.energy
    p_phi = p.p_phi

    # ghesmate 1: faghat harekat jesm (baraye shabih saz)
    th = p.theta0
    w = p.theta_dot0
    ph = p.phi0
    theta_arr = np.zeros(n)
    phi_arr = np.zeros(n)
    for i in range(n):
        theta_arr[i] = th
        phi_arr[i] = ph
        for _ in range(substeps):
            th, w, ph = _rk4(p, (th, w, ph), h, p_phi)

    # ghesmate 2: theta_dot har frame faghat az moadele energy
    t_arr = np.zeros(n)
    theta_dot_arr = np.zeros(n)
    radical_arr = np.zeros(n)
    x_arr = np.zeros(n)
    y_arr = np.zeros(n)
    z_arr = np.zeros(n)
    g_arr = np.zeros(n)

    for i in range(n):
        th = theta_arr[i]
        ph = phi_arr[i]
        s = math.sin(th)

        # alamat theta_dot = jahat harekat theta (az taghire theta dar frame haye kenari)
        if i == 0:
            diff = theta_arr[1] - theta_arr[0]
        elif i == n - 1:
            diff = theta_arr[i] - theta_arr[i - 1]
        else:
            diff = theta_arr[i + 1] - theta_arr[i - 1]
        sign = 1.0
        if diff < 0:
            sign = -1.0

        eq, rad = theta_dot_from_energy(p, th, sign, E, p_phi)
        if math.isnan(eq) and abs(rad) < 1e-9:
            eq = 0.0  # nogte bargasht: radical ba khataye gerd kardan kami manfi shode, dar asl sefr ast

        phi_dot = _deriv(p, th, eq, p_phi)[2]

        t_arr[i] = i / fps
        theta_dot_arr[i] = eq
        radical_arr[i] = rad
        x_arr[i] = p.R * s * math.cos(ph)
        y_arr[i] = p.R * s * math.sin(ph)
        z_arr[i] = p.R * (1 + math.cos(th))
        g_arr[i] = g_force(p, th, eq, phi_dot)

    return {
        "t": t_arr,
        "theta": theta_arr,
        "theta_dot": theta_dot_arr,
        "radical": radical_arr,
        "phi": phi_arr,
        "x": x_arr,
        "y": y_arr,
        "z": z_arr,
        "g_force": g_arr,
    }
