import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import data.datasheet_2026 as ds
import steady_state as ss
from imep_calculation import export_pegged_filtered_ensemble_data

ifile = loadmat("data/ifile_2000FL.mat", simplify_cells=True)["ifile"]
cyl1 = ifile["PCYL1"]
man1 = ifile["PMAN1"]
exh1 = ifile["PEXH1"]
inj1 = ifile["INJ1"]
speed = ifile["SPEED"]


pressure_data = export_pegged_filtered_ensemble_data(cyl1)
# print(len(pressure_data))


def compute_FFT(filtered_pressure_data):
    fourier_coeffs = np.fft.rfft(filtered_pressure_data)
    return fourier_coeffs

def scale_FFT_coeffs(FFT_coeffs):
    coeff_amplitudes = np.abs(FFT_coeffs)
    scaled_coeffs = coeff_amplitudes/7200
    (scaled_coeffs[1:-1]) *= 2
    return scaled_coeffs

def fourier_approx(fft_coeffs_raw, k_index, original_pressures):
    coeffs = fft_coeffs_raw.copy()
    coeffs[(k_index+1):] = 0
    pressure_approx = np.fft.irfft(coeffs, n=len(original_pressures))
    return pressure_approx

def compute_instant_torque(cyl, filtered_pressure_data, rpm, ):
    relative_piston_pressure = filtered_pressure_data - (ss.data["p_baro"][6] / 1e3)
    f_g = 1e5 * relative_piston_pressure * np.pi * (ds.BORE_MM / 1e3)**2 / 4

    theta = np.deg2rad(cyl["axis"])
    rod_lambda = (ds.STROKE_MM/1e3/2) / (ds.CONROD_LENGTH_MM/1e3)
    beta = np.arcsin(rod_lambda * np.sin(theta))
    piston_acceleration = (2 * np.pi * rpm/60)**2 * (ds.STROKE_MM/1e3/2) * (np.cos(theta) + rod_lambda * np.cos(2*theta) / np.cos(beta))
    f_i = -1 * ds.RECIPROCATING_MASS_KG * piston_acceleration
    f_net = (f_g + f_i) / np.cos(beta)
    f_t = f_net * np.sin(theta + beta)
    m_s = f_t * (ds.STROKE_MM/1e3/2)
    
    return m_s

def compute_combined_torques(cyl1_instant_torque):
    m_s_3 = np.roll(cyl1_instant_torque, 1800)
    m_s_4 = np.roll(cyl1_instant_torque, 3600)
    m_s_2 = np.roll(cyl1_instant_torque, 5400)
    return cyl1_instant_torque + m_s_3 + m_s_4 + m_s_2 

def compute_tangential_pressure(torque):
    return torque / (ds.DISPLACEMENT_VD_L/1e3) * 2 / 1e5




def plot_generic(x_data, y_data, log= False):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(x_data, y_data, "", label=r"data")
    if log is True: 
        ax.set_yscale("log")
    ax.set_xlabel("")
    plt.xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    ax.set_ylabel("")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


def plot_harmonics_stem_pressure(fourier_amplitudes, number_of_harmonics):
    harmonic_orders = np.arange(number_of_harmonics + 1) / 2
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.stem(harmonic_orders, fourier_amplitudes[:number_of_harmonics + 1])
    ax.set_xlabel("Engine order k [-]")
    ax.set_ylabel("Pressure amplitude [bar]")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_harmonics_stem_torque(fourier_amplitudes, number_of_harmonics):
    harmonic_orders = np.arange(number_of_harmonics + 1) / 2
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.stem(harmonic_orders, fourier_amplitudes[:number_of_harmonics + 1])
    ax.set_xlabel("Engine order k [-]")
    ax.set_ylabel("Torque [Nm]")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


def plot_instant_torque(crank_angles, cyl_torque):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles+360, cyl_torque, "", label="Instantaneous torque")
    ax.set_xlabel("CA°")
    ax.set_xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    ax.set_ylabel("Torque [Nm]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_instant_tangential_pressure(crank_angles, cyl_tangential_pressure):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles+360, cyl_tangential_pressure, "", label="Tangential pressure")
    ax.set_xlabel("CA°")
    ax.set_xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    ax.set_ylabel("Pressure [bar]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_multicyl_combined_torques(crank_angles, cyl1_torque, combined_instant_torque):
    m_s_1 = cyl1_torque
    m_s_3 = np.roll(m_s_1, 1800)
    m_s_4 = np.roll(m_s_1, 3600)
    m_s_2 = np.roll(m_s_1, 5400)
    m_s_avg = np.full_like(m_s_1, np.average(combined_instant_torque))

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles+360, m_s_1, ":", label=r"cyl. 1")
    ax.plot(crank_angles+360, m_s_3, ":", label=r"cyl. 3")
    ax.plot(crank_angles+360, m_s_4, ":", label=r"cyl. 4")
    ax.plot(crank_angles+360, m_s_2, ":", label=r"cyl. 2")
    ax.plot(crank_angles+360, combined_instant_torque, "", color="#6A6A6A", label=r"combined")
    ax.plot(crank_angles+360, m_s_avg, "--", color="#FF00009F", label=r"average")
    ax.set_xlabel("CA°")
    ax.set_xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    ax.set_ylabel("Torque [Nm]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


def plot_real_vs_fourier_pressure(crank_angles, real_pressures, fourier_approx_pressures, n_harmonics):
    plt.plot(crank_angles+360, real_pressures, label="Filtered pressure")
    plt.plot(crank_angles+360, fourier_approx_pressures, "--", label=f"First {n_harmonics} harmonics approx.")
    plt.xlabel("Crank angle [°]")
    plt.xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    plt.ylabel("Pressure [bar]")
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_real_vs_fourier_torque(crank_angles, real_pressures, fourier_approx_pressures, n_harmonics):
    plt.plot(crank_angles+360, real_pressures, label="Torque")
    plt.plot(crank_angles+360, fourier_approx_pressures, "--", label=f"First {n_harmonics} harmonics")
    plt.xlabel("Crank angle [°]")
    plt.xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    plt.ylabel("Torque [Nm]")
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_single_rotating_vector(instant_torque):
    k = 1  # Engine order 0.5
    N = len(instant_torque)
    fig, ax = plt.subplots()

    for cylinder, shift in [(1, 0), (3, 1800), (4, 3600), (2, 5400)]:
        torque = np.roll(instant_torque, shift)
        z = (2 / N) * compute_FFT(torque)[k]

        ax.plot([0, z.real], [0, z.imag], color="red")
        ax.annotate(str(cylinder), (z.real, z.imag),
                    xytext=(4, 4), textcoords="offset points")

    radius = abs(z)  # All four shifted copies have the same harmonic amplitude
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="black")) # type: ignore
    ax.set_aspect("equal")
    ax.set_title(f"Engine order = {k / 2:g}")
    ax.grid(True, alpha=0.3)
    plt.show()

def plot_rotating_vector(instant_torque):

    N = len(instant_torque)
    # Compute the FFT of each cylinder
    spectra = {}
    for j, cylinder in enumerate([1, 3, 4, 2]):

        torque = np.roll(instant_torque, j * N // 4)

        spectra[cylinder] = 2 * compute_FFT(torque) / N
    # Create six subplots
    fig, axes = plt.subplots(2, 3,figsize=(12, 8),layout="constrained")
    # FFT indices 1 to 6 correspond to orders 0.5 to 3
    for n, ax in enumerate(axes.flat, start=1):

        # Group overlapping vectors
        groups = {}
        for cylinder in sorted(spectra):
            z = spectra[cylinder][n]
            groups.setdefault(np.round(z, 8), []).append(str(cylinder))

        # Reference circle
        radius = abs(spectra[1][n])
        circle = plt.Circle((0, 0), radius, fill=False, color="black") # type: ignore

        ax.add_patch(circle)

        # Draw the rotating vectors
        for z, labels in groups.items():

            ax.annotate("",xy=(z.real, z.imag),xytext=(0, 0),arrowprops=dict(arrowstyle="->",color="red",lw=1.6))

            ax.text(1.17 * z.real,1.17 * z.imag,",".join(labels),ha="center",va="center")

        # Magnitude of the resultant vector
        total = abs(sum(s[n] for s in spectra.values()))

        ax.set_title(f"Order {n/2:g} | Sum {total:.1f} N·m")

        ax.set_xlabel("Real [N·m]")
        ax.set_ylabel("Imaginary [N·m]")

        ax.set_xlim(-1.5 * radius, 1.5 * radius)
        ax.set_ylim(-1.5 * radius, 1.5 * radius)

        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

    plt.show()






########################################
########### RUNNING SECTION ############
########################################

n_harmonics = 10

fft_coeffs_raw = compute_FFT(pressure_data)
scaled_fft_coeffs = scale_FFT_coeffs(fft_coeffs_raw)
approximated_pressures = fourier_approx(fft_coeffs_raw, n_harmonics, pressure_data)

instant_torque = compute_instant_torque(cyl1, pressure_data, 2000)
instant_tangential_pressure = compute_tangential_pressure(instant_torque)
torque_fft_coeffs_raw = compute_FFT(instant_torque)
torque_scaled_fft_coeffs = scale_FFT_coeffs(torque_fft_coeffs_raw)
approximated_torques = fourier_approx(torque_fft_coeffs_raw, n_harmonics, instant_torque)

combined_instant_torque = compute_combined_torques(instant_torque)
combined_torque_fft_coeffs_raw = compute_FFT(combined_instant_torque)
combined_torque_scaled_fft_coeffs = scale_FFT_coeffs(combined_torque_fft_coeffs_raw)
approximated_combined_torque = fourier_approx(combined_torque_fft_coeffs_raw, n_harmonics, combined_instant_torque)


plot_harmonics_stem_pressure(scaled_fft_coeffs, n_harmonics)
plot_real_vs_fourier_pressure(cyl1["axis"], pressure_data, approximated_pressures, n_harmonics)

plot_instant_torque(cyl1["axis"], instant_torque)
plot_instant_tangential_pressure(cyl1["axis"], instant_tangential_pressure)
plot_multicyl_combined_torques(cyl1["axis"], instant_torque, combined_instant_torque)

plot_harmonics_stem_torque(torque_scaled_fft_coeffs, n_harmonics)
plot_real_vs_fourier_torque(cyl1["axis"], instant_torque, approximated_torques, n_harmonics)

plot_harmonics_stem_torque(combined_torque_scaled_fft_coeffs, n_harmonics)
plot_real_vs_fourier_torque(cyl1["axis"], combined_instant_torque, approximated_combined_torque, n_harmonics)
plot_rotating_vector(instant_torque)