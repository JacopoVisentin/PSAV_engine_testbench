import numpy as np
import matplotlib.pyplot as plt
import data.datasheet_2026 as ds


measurements = ds.load_measurements(ds.DATASHEET_PATH) #original unchanged dataframe
data = measurements.copy()

# print(data.head())
# print(data.columns)


def compute_uncorrected_power(df) -> list:
    df["P_dyno_W"] = df["T_dyno"] * 2*np.pi * df["n_engine"] / 60
    return df["P_dyno_W"]

def compute_corrected_power_torque(df) -> tuple:
    # pressures in kPa
    p_sat_Ta = (ds.A0_WATER
                + ds.A1_WATER * df["T_snorkel"]
                + ds.A2_WATER * df["T_snorkel"]**2
                + ds.A3_WATER * df["T_snorkel"]**3
                + ds.A4_WATER * df["T_snorkel"]**4)
    
    p_0_dry = 99
    p_a_dry = df["p_baro"] * 1e-1 - p_sat_Ta * df["Rel_Hum_Air"] / 100

    T_0 = 298

    f_a = (p_0_dry/p_a_dry)**0.7 * ((df["T_snorkel"]+273.15)/T_0)**1.2

    q_f = df["qm_fuel"] * 1e6 * 2 / (60 * df["n_engine"]) / ds.DISPLACEMENT_TOTAL_L
    q_c =   q_f / ((df["p_i_MF"]+df["p_baro"])/10) * (df["p_baro"]/10)

    f_m = np.select([q_c < 37.2, q_c > 65], [0.2, 1.2], default=0.036 * q_c - 1.14)

    mu_c = (f_a)**f_m

    df["mu_c"] = mu_c
    df["T_corrected_Nm"] = mu_c * df["T_dyno"]
    df["P_corrected_W"] = mu_c * compute_uncorrected_power(df)

    return df["mu_c"], df["T_corrected_Nm"], df["P_corrected_W"]

def compute_eta_f(df) -> list:
    df["eta_f"] = df["P_corrected_W"] / (df["qm_fuel"] / 3600) / (ds.LHV_FUEL)
    return df["eta_f"]

def compute_bsfc(df) -> list:
    df["bsfc_g_kWh"] = 3600 / (df["eta_f"] * ds.LHV_FUEL * 1e-6)
    return df["bsfc_g_kWh"]

def compute_VE(df) -> list:
    R_EGR = ds.CP_EGR * (ds.GAMMA_EGR - 1) / ds.GAMMA_EGR
    R_mix = (df["qm_air"] * ds.R_AIR + df["qm_EGR"] * R_EGR) / (df["qm_air"] + df["qm_EGR"])

    df["lambda_v"] = (2 / df["n_engine"] / 60)*(df["qm_air"] + df["qm_EGR"]) / (ds.DISPLACEMENT_TOTAL_L / 1e3) * (R_mix * (df["T_i_MF"] + 273.15) / ((df["p_i_MF"] + df["p_baro"])*100))
    
    return df["lambda_v"]




def plot_correction_factor(df) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(df["n_engine"], df["mu_c"], "", label="Correction factor")
    ax.axhline(1, color="gray", linestyle="--", label="No correction")

    ax.set_xlabel("Engine speed [rpm]")
    ax.set_ylabel(r"Correction factor $\mu_c$ [-]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()

def plot_power_torque_separate(df) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    ax1.plot(df["n_engine"], df["T_dyno"], "", label="Measured")
    ax1.plot(df["n_engine"], df["T_corrected_Nm"], "", label="Corrected")
    ax1.set_ylabel("Torque [Nm]")
    ax1.set_ylim(225, 450)
    ax1.legend()
    ax1.grid(True)

    ax2.plot(df["n_engine"], df["P_dyno_W"] / 1000, "", label="Measured")
    ax2.plot(df["n_engine"], df["P_corrected_W"] / 1000, "", label="Corrected")
    ax2.set_ylabel("Power [kW]")
    ax2.set_xlabel("Engine speed [rpm]")
    ax2.set_ylim(20, 140)
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()

def plot_power_torque_combined(df) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 5))

    rpm = df["n_engine"]

    ax1.plot(rpm, df["T_dyno"], "", color="tab:blue",
             label="Measured torque")
    ax1.plot(rpm, df["T_corrected_Nm"], "--", color="tab:blue",
             label="Corrected torque")

    ax1.plot(rpm, df["P_dyno_W"] / 1000, "", color="tab:red",
             label="Measured power")
    ax1.plot(rpm, df["P_corrected_W"] / 1000, "--", color="tab:red",
             label="Corrected power")

    ax1.set_xlabel("Engine speed [rpm]")
    ax1.set_ylabel("Torque [Nm] | Power [kW]")

    ax1.set_ylim(0, 450)
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()

def plot_eta_f(df) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(df["n_engine"], df["eta_f"], "", label=r"$\eta_f$")

    ax.set_xlabel("Engine speed [rpm]")
    ax.set_ylabel("Fuel Conversion Efficiency [-]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()

def plot_eta_f_vs_T(df) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(df["T_corrected_Nm"], df["eta_f"], marker="o", markersize=5, label=r"$\eta_f$")
    for _, row in df.iterrows():
        if row["n_engine"] in [850, 3850]:
            ax.annotate(
                f'{int(row["n_engine"])} rpm',
                (row["T_corrected_Nm"], row["eta_f"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=9
            )

    ax.set_xlabel("Corrected Torque [Nm]")
    ax.set_ylabel("Fuel Conversion Efficiency [-]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()

def plot_bsfc(df) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(df["n_engine"], df["bsfc_g_kWh"], "", label="bsfc")

    ax.set_xlabel("Engine speed [rpm]")
    ax.set_ylabel("Brake Specific Fuel Consumption [g/kWh]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()

def plot_bsfc_vs_T(df) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(df["T_corrected_Nm"], df["bsfc_g_kWh"], marker="o", markersize=5, label="bsfc")
    for _, row in df.iterrows():
        if row["n_engine"] in [850, 3850]:
            ax.annotate(
                f'{int(row["n_engine"])} rpm',
                (row["T_corrected_Nm"], row["bsfc_g_kWh"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=9
            )

    ax.set_xlabel("Corrected Torque [Nm]")
    ax.set_ylabel("Brake Specific Fuel Consumption [g/kWh]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()

def plot_volumetric_efficiency(df) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(df["n_engine"], df["lambda_v"], "", label=r"$\lambda_v$")

    ax.set_xlabel("Engine speed [rpm]")
    ax.set_ylabel("Volumetric Efficiency [-]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()

def plot_volumetric_efficiency_vs_T(df) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(df["T_corrected_Nm"], df["lambda_v"], marker='o', markersize=5, label=r"$\lambda_v$")
    for _, row in df.iterrows():
        if row["n_engine"] in [850, 3850]:
            ax.annotate(
                f'{int(row["n_engine"])} rpm',
                (row["T_corrected_Nm"], row["lambda_v"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=9
            )
    ax.set_xlabel("Engine speed [rpm]")
    ax.set_ylabel("Volumetric Efficiency [-]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()

def export_complete_dataset():
    compute_uncorrected_power(data)
    compute_corrected_power_torque(data)
    compute_eta_f(data)
    compute_bsfc(data)
    compute_VE(data)
    return data


########################################
########### RUNNING SECTION ############
########################################

if __name__ == "__main__":

    # print(data.head())
    P_dyno_W = compute_uncorrected_power(data)
    mu_c, T_corrected_Nm, P_corrected_W = compute_corrected_power_torque(data)
    eta_f = compute_eta_f(data)
    bsfc_g_kWh = compute_bsfc(data)
    lambda_v = compute_VE(data)

    print(data) # prints all data including the newly calculated results with all numerical values needed for the report

    plot_correction_factor(data)
    plot_power_torque_separate(data)
    plot_power_torque_combined(data)
    plot_eta_f(data)
    plot_eta_f_vs_T(data)
    plot_bsfc(data)
    plot_bsfc_vs_T(data)
    plot_volumetric_efficiency(data)
    plot_volumetric_efficiency_vs_T(data)
