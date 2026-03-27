import os
import json
import math
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

BUNDLE_PATH = Path(r"/home/rupesh/Saudi/RC_Beam_Mathematics_MDPI_Outputs_20260324_041511/12_gui/rc_beam_gui_runtime_bundle.joblib")

if not BUNDLE_PATH.exists():
    raise FileNotFoundError(f"GUI runtime bundle not found: {BUNDLE_PATH}")

BUNDLE = joblib.load(BUNDLE_PATH)

FINAL_SURROGATE_NAME = BUNDLE["final_surrogate_name"]
FINAL_OPTIMIZER_NAME = BUNDLE["final_optimizer_name"]
CAL_BETA = float(BUNDLE["cal_beta"])
SURROGATE_FEATURE_COLUMNS = BUNDLE["surrogate_feature_columns"]
DESIGN_VAR_ORDER = BUNDLE["design_var_order"]
CONTINUOUS_BOUNDS = BUNDLE["continuous_bounds"]
DISCRETE_OPTIONS = BUNDLE["discrete_options"]
SCENARIOS = BUNDLE["scenarios"]
BOOTSTRAP_MODELS_FULL_DEV = BUNDLE["bootstrap_models_full_dev"]
PRIMARY_SURROGATE_MODEL = BUNDLE["primary_surrogate_model"]
RC_FRONT_DF = BUNDLE["rc_front_df"]
REPRESENTATIVE_FRONT_DF = BUNDLE["representative_front_df"]
REPRESENTATIVE_SOLUTIONS_DF = BUNDLE["representative_solutions_df"]
VALIDATION_CASES_DF = BUNDLE["validation_cases_df"]
DEFAULT_COVER_MM = float(BUNDLE["default_cover_mm"])

plt.rcParams["font.family"] = ["CMU Serif", "Times", "DejaVu Serif"]

def add_engineered_features(df):
    out = df.copy()
    out["Section_Area_mm2"] = out["Beam_Width_mm"] * out["Beam_Height_mm"]
    out["Geometric_Volume_mm3"] = out["Beam_Length_mm"] * out["Beam_Width_mm"] * out["Beam_Height_mm"]
    out["Span_to_Depth_Ratio"] = out["Beam_Length_mm"] / out["Beam_Height_mm"]
    out["Width_to_Depth_Ratio"] = out["Beam_Width_mm"] / out["Beam_Height_mm"]
    out["Reinforcement_Index"] = out["Longitudinal_Reinforcement_Ratio_percent"] * (
        out["Steel_Yield_Strength_MPa"] / out["Concrete_Compressive_Strength_MPa"]
    )
    out["Transverse_Index"] = (out["Stirrup_Diameter_mm"] ** 2) / out["Stirrup_Spacing_mm"]
    out["Section_Modulus_Proxy_mm3"] = out["Beam_Width_mm"] * (out["Beam_Height_mm"] ** 2)
    return out

def compute_material_response_terms(df, cover_mm=25.0, steel_density=7850.0):
    out = df.copy()
    out["Concrete_Volume_m3"] = 1e-9 * out["Beam_Length_mm"] * out["Beam_Width_mm"] * out["Beam_Height_mm"]
    out["Longitudinal_Steel_Area_mm2"] = (
        (out["Longitudinal_Reinforcement_Ratio_percent"] / 100.0)
        * out["Beam_Width_mm"] * out["Beam_Height_mm"]
    )
    out["Longitudinal_Steel_Mass_kg"] = steel_density * out["Longitudinal_Steel_Area_mm2"] * out["Beam_Length_mm"] * 1e-9
    out["Stirrup_Centerline_Length_mm"] = (
        2.0 * ((out["Beam_Width_mm"] - 2.0 * cover_mm) + (out["Beam_Height_mm"] - 2.0 * cover_mm))
        + 10.0 * out["Stirrup_Diameter_mm"]
    )
    out["Stirrup_Area_mm2"] = np.pi * (out["Stirrup_Diameter_mm"] ** 2) / 4.0
    out["Number_of_Stirrups"] = out["Beam_Length_mm"] / out["Stirrup_Spacing_mm"]
    out["Transverse_Steel_Mass_kg"] = steel_density * out["Stirrup_Area_mm2"] * out["Stirrup_Centerline_Length_mm"] * out["Number_of_Stirrups"] * 1e-9
    out["Total_Steel_Mass_kg"] = out["Longitudinal_Steel_Mass_kg"] + out["Transverse_Steel_Mass_kg"]
    return out

def snap_to_nearest_allowed(values, allowed_values):
    arr = np.asarray(values, dtype=float).reshape(-1, 1)
    allowed = np.asarray(allowed_values, dtype=float).reshape(1, -1)
    idx = np.argmin(np.abs(arr - allowed), axis=1)
    return allowed.flatten()[idx]

def repair_design_dataframe(df, continuous_bounds, discrete_options):
    out = df.copy()
    for col, bounds in continuous_bounds.items():
        out[col] = out[col].clip(bounds[0], bounds[1])

    for col, allowed in discrete_options.items():
        out[col] = snap_to_nearest_allowed(out[col].values, allowed)

    out["Longitudinal_Reinforcement_Ratio_percent"] = out["Longitudinal_Reinforcement_Ratio_percent"].clip(1.0, 2.5)
    ratio = out["Beam_Length_mm"] / out["Beam_Height_mm"]
    too_low = ratio < 4.0
    too_high = ratio > 12.0
    out.loc[too_low, "Beam_Height_mm"] = out.loc[too_low, "Beam_Length_mm"] / 4.0
    out.loc[too_high, "Beam_Height_mm"] = out.loc[too_high, "Beam_Length_mm"] / 12.0
    out["Beam_Height_mm"] = out["Beam_Height_mm"].clip(
        continuous_bounds["Beam_Height_mm"][0],
        continuous_bounds["Beam_Height_mm"][1]
    )
    return out

def predict_rc_case(df_one):
    df_one = repair_design_dataframe(df_one, CONTINUOUS_BOUNDS, DISCRETE_OPTIONS)
    df_one = add_engineered_features(df_one)
    df_one = compute_material_response_terms(df_one, cover_mm=DEFAULT_COVER_MM)

    Xf = df_one[SURROGATE_FEATURE_COLUMNS].copy()
    pred_matrix = []
    for mdl in BOOTSTRAP_MODELS_FULL_DEV:
        pred_matrix.append(np.asarray(mdl.predict(Xf), dtype=float))
    pred_matrix = np.vstack(pred_matrix)

    mu = float(pred_matrix.mean(axis=0)[0])
    sigma = float(pred_matrix.std(axis=0, ddof=1)[0])
    p_rob = float(mu - CAL_BETA * sigma)

    out = df_one.copy()
    out["Mu_kN"] = mu
    out["Sigma_kN"] = sigma
    out["P_rob_kN"] = p_rob
    return out

# def random_population(pop_size, seed=2026):
#     rng = np.random.default_rng(seed)
#     X = []
#     for _ in range(pop_size):
#         row = {
#             "Beam_Length_mm": rng.uniform(*CONTINUOUS_BOUNDS["Beam_Length_mm"]),
#             "Beam_Width_mm": rng.uniform(*CONTINUOUS_BOUNDS["Beam_Width_mm"]),
#             "Beam_Height_mm": rng.uniform(*CONTINUOUS_BOUNDS["Beam_Height_mm"]),
#             "Longitudinal_Reinforcement_Ratio_percent": rng.uniform(*CONTINUOUS_BOUNDS["Longitudinal_Reinforcement_Ratio_percent"]),
#             "Stirrup_Spacing_mm": float(rng.choice(DISCRETE_OPTIONS["Stirrup_Spacing_mm"])),
#             "Stirrup_Diameter_mm": float(rng.choice(DISCRETE_OPTIONS["Stirrup_Diameter_mm"])),
#             "Steel_Yield_Strength_MPa": float(rng.choice(DISCRETE_OPTIONS["Steel_Yield_Strength_MPa"])),
#             "Concrete_Compressive_Strength_MPa": float(rng.choice(DISCRETE_OPTIONS["Concrete_Compressive_Strength_MPa"]))
#         }
#         X.append(row)
#     return pd.DataFrame(X)

# def run_quick_optimization(p_req_kN, pop_size=80, generations=120, seed=2026):
#     rng = np.random.default_rng(seed)
#     pop = random_population(pop_size, seed=seed)

#     for gen in range(generations):
#         pred = predict_rc_case(pop.copy())
#         pred["Constraint_Violation"] = np.maximum(p_req_kN - pred["P_rob_kN"], 0.0)
#         pred["Balanced_Score"] = (
#             pred["Concrete_Volume_m3"].rank(pct=True)
#             + pred["Total_Steel_Mass_kg"].rank(pct=True)
#             + (-pred["P_rob_kN"]).rank(pct=True)
#             + 0.25 * pred["Sigma_kN"].rank(pct=True)
#             + 2.0 * (pred["Constraint_Violation"] > 0).astype(float)
#         )
#         pred = pred.sort_values(["Constraint_Violation", "Balanced_Score"]).reset_index(drop=True)
#         elites = pred.head(max(10, pop_size // 4)).copy()

#         children = []
#         while len(children) < pop_size:
#             p1 = elites.sample(1, random_state=int(rng.integers(0, 10**9))).iloc[0]
#             p2 = elites.sample(1, random_state=int(rng.integers(0, 10**9))).iloc[0]
#             child = {}
#             for col in DESIGN_VAR_ORDER:
#                 if col in DISCRETE_OPTIONS:
#                     child[col] = float(rng.choice([p1[col], p2[col]]))
#                     if rng.random() < 0.08:
#                         child[col] = float(rng.choice(DISCRETE_OPTIONS[col]))
#                 else:
#                     alpha = rng.uniform(0.2, 0.8)
#                     val = alpha * float(p1[col]) + (1 - alpha) * float(p2[col])
#                     span = CONTINUOUS_BOUNDS[col][1] - CONTINUOUS_BOUNDS[col][0]
#                     if rng.random() < 0.12:
#                         val = val + rng.normal(0.0, 0.05 * span)
#                     child[col] = float(val)
#             children.append(child)

#         pop = pd.DataFrame(children)
#         pop = repair_design_dataframe(pop, CONTINUOUS_BOUNDS, DISCRETE_OPTIONS)

#     final_pred = predict_rc_case(pop.copy())
#     final_pred["Constraint_Violation"] = np.maximum(p_req_kN - final_pred["P_rob_kN"], 0.0)
#     final_pred = final_pred[final_pred["Constraint_Violation"] <= 1e-12].copy()
#     if final_pred.shape[0] == 0:
#         final_pred = predict_rc_case(pop.copy())
#         final_pred["Constraint_Violation"] = np.maximum(p_req_kN - final_pred["P_rob_kN"], 0.0)

#     final_pred["Balanced_Score"] = (
#         final_pred["Concrete_Volume_m3"].rank(pct=True)
#         + final_pred["Total_Steel_Mass_kg"].rank(pct=True)
#         + (-final_pred["P_rob_kN"]).rank(pct=True)
#         + 0.25 * final_pred["Sigma_kN"].rank(pct=True)
#     )
#     final_pred = final_pred.sort_values(["Constraint_Violation", "Balanced_Score"]).reset_index(drop=True)
#     return final_pred

class RCBeamGUI:
    def __init__(self, root):
        self.root = root
        self.root.title(f"RC Beam NSGA-II Decision Support Interface")
        self.root.geometry("1450x900")

        self.current_prediction_df = None
        self.current_optimization_df = None

        self._build_layout()
        self._populate_defaults()
        self._load_validation_cases()

    def _build_layout(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True)

        self.tab_input = ttk.Frame(self.notebook)
        self.tab_surrogate = ttk.Frame(self.notebook)
        self.tab_optimization = ttk.Frame(self.notebook)
        self.tab_visualization = ttk.Frame(self.notebook)
        self.tab_validation = ttk.Frame(self.notebook)
        self.tab_export = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_input, text="Input")
        self.notebook.add(self.tab_surrogate, text="Surrogate")
        self.notebook.add(self.tab_optimization, text="Optimization")
        self.notebook.add(self.tab_visualization, text="Visualization")
        self.notebook.add(self.tab_validation, text="Validation")
        self.notebook.add(self.tab_export, text="Export")

        self.input_vars = {}
        form = ttk.LabelFrame(self.tab_input, text="RC Beam Design Inputs")
        form.pack(fill="x", padx=12, pady=12)

        row = 0
        for label, key in [
            ("Beam Length (mm)", "Beam_Length_mm"),
            ("Beam Width (mm)", "Beam_Width_mm"),
            ("Beam Height (mm)", "Beam_Height_mm"),
            ("Longitudinal Reinforcement Ratio (%)", "Longitudinal_Reinforcement_Ratio_percent"),
            ("Stirrup Spacing (mm)", "Stirrup_Spacing_mm"),
            ("Stirrup Diameter (mm)", "Stirrup_Diameter_mm"),
            ("Steel Yield Strength (MPa)", "Steel_Yield_Strength_MPa"),
            ("Concrete Compressive Strength (MPa)", "Concrete_Compressive_Strength_MPa")
        ]:
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=6)
            var = tk.StringVar()
            ent = ttk.Entry(form, textvariable=var, width=22)
            ent.grid(row=row, column=1, sticky="w", padx=8, pady=6)
            self.input_vars[key] = var
            row += 1

        self.scenario_var = tk.StringVar()
        ttk.Label(form, text="Required Capacity Scenario").grid(row=0, column=2, sticky="w", padx=12, pady=6)
        self.scenario_combo = ttk.Combobox(form, textvariable=self.scenario_var, values=list(SCENARIOS.keys()), width=24, state="readonly")
        self.scenario_combo.grid(row=0, column=3, sticky="w", padx=8, pady=6)

        self.pop_var = tk.StringVar(value="80")
        self.gen_var = tk.StringVar(value="120")
        ttk.Label(form, text="Population Size").grid(row=1, column=2, sticky="w", padx=12, pady=6)
        ttk.Entry(form, textvariable=self.pop_var, width=18).grid(row=1, column=3, sticky="w", padx=8, pady=6)
        ttk.Label(form, text="Generations").grid(row=2, column=2, sticky="w", padx=12, pady=6)
        ttk.Entry(form, textvariable=self.gen_var, width=18).grid(row=2, column=3, sticky="w", padx=8, pady=6)

        btn_frame = ttk.Frame(form)
        btn_frame.grid(row=8, column=0, columnspan=4, sticky="w", padx=8, pady=10)
        ttk.Button(btn_frame, text="Predict Current Design", command=self.predict_current_design).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Load Final Optimizer Front", command=self.load_final_optimizer_front).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Load Representative Case", command=self.load_representative_case).pack(side="left", padx=5)

        # surrogate tab
        self.surrogate_text = tk.Text(self.tab_surrogate, wrap="word", height=24, font=("CMU Serif", 12))
        self.surrogate_text.pack(fill="both", expand=True, padx=12, pady=12)

        # optimization tab
        self.opt_tree = ttk.Treeview(self.tab_optimization, show="headings", height=20)
        self.opt_tree.pack(fill="both", expand=True, padx=12, pady=12)

        opt_cols = [
            "Beam_Length_mm", "Beam_Width_mm", "Beam_Height_mm",
            "Longitudinal_Reinforcement_Ratio_percent", "Stirrup_Spacing_mm",
            "Stirrup_Diameter_mm", "Steel_Yield_Strength_MPa", "Concrete_Compressive_Strength_MPa",
            "Concrete_Volume_m3", "Total_Steel_Mass_kg", "Mu_kN", "Sigma_kN", "P_rob_kN"
        ]
        self.opt_tree["columns"] = opt_cols
        for c in opt_cols:
            self.opt_tree.heading(c, text=c)
            self.opt_tree.column(c, width=120, anchor="center")

        # visualization tab
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.tab_visualization)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=12)

        # validation tab
        self.validation_text = tk.Text(self.tab_validation, wrap="word", height=24, font=("CMU Serif", 12))
        self.validation_text.pack(fill="both", expand=True, padx=12, pady=12)

        # export tab
        export_frame = ttk.Frame(self.tab_export)
        export_frame.pack(fill="both", expand=True, padx=12, pady=12)
        ttk.Button(export_frame, text="Export Current Prediction", command=self.export_prediction).pack(anchor="w", pady=4)
        ttk.Button(export_frame, text="Export Current Optimization Front", command=self.export_optimization).pack(anchor="w", pady=4)

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(self.root, textvariable=self.status_var, relief="sunken", anchor="w").pack(fill="x", side="bottom")

    def _populate_defaults(self):
        defaults = {
            "Beam_Length_mm": 3200.0,
            "Beam_Width_mm": 280.0,
            "Beam_Height_mm": 520.0,
            "Longitudinal_Reinforcement_Ratio_percent": 1.80,
            "Stirrup_Spacing_mm": 150.0,
            "Stirrup_Diameter_mm": 10.0,
            "Steel_Yield_Strength_MPa": 500.0,
            "Concrete_Compressive_Strength_MPa": 35.0
        }
        for k, v in defaults.items():
            self.input_vars[k].set(str(v))
        if len(SCENARIOS) > 0:
            self.scenario_var.set(list(SCENARIOS.keys())[-1])

    def _current_input_df(self):
        data = {}
        for k, var in self.input_vars.items():
            data[k] = float(var.get())
        return pd.DataFrame([data])

    def predict_current_design(self):
        try:
            df = self._current_input_df()
            pred = predict_rc_case(df)
            self.current_prediction_df = pred.copy()

            msg = []
            msg.append(f"Final surrogate: CatBoost")
            msg.append(f"Final optimizer: NSGA-II")
            msg.append("")
            for c in DESIGN_VAR_ORDER:
                msg.append(f"{c}: {pred.iloc[0][c]:.4f}")
            msg.append("")
            for c in ["Concrete_Volume_m3", "Longitudinal_Steel_Mass_kg", "Transverse_Steel_Mass_kg", "Total_Steel_Mass_kg", "Mu_kN", "Sigma_kN", "P_rob_kN"]:
                msg.append(f"{c}: {pred.iloc[0][c]:.6f}")

            self.surrogate_text.delete("1.0", tk.END)
            self.surrogate_text.insert(tk.END, "\n".join(msg))
            self.status_var.set("Prediction completed.")
            self.notebook.select(self.tab_surrogate)
        except Exception as e:
            messagebox.showerror("Prediction error", str(e))

    def load_final_optimizer_front(self):
        try:
            scenario_name = self.scenario_var.get()
            if not scenario_name:
                raise ValueError("Please select a required capacity scenario.")

            if not isinstance(RC_FRONT_DF, pd.DataFrame) or RC_FRONT_DF.shape[0] == 0:
                raise RuntimeError("No RC front data found in the GUI runtime bundle.")

            df = RC_FRONT_DF[
                (RC_FRONT_DF["Scenario"].astype(str) == str(scenario_name)) &
                (RC_FRONT_DF["Algorithm"].astype(str) == str(FINAL_OPTIMIZER_NAME))
            ].copy()

            if df.shape[0] == 0:
                raise RuntimeError(f"No saved front found for Scenario_C_Q85 and NSGA-II.")

            df = df.sort_values(
                ["Feasible", "Constraint_Violation", "Concrete_Volume_m3", "Total_Steel_Mass_kg", "P_rob_kN"],
                ascending=[False, True, True, True, False]
            ).reset_index(drop=True)

            self.current_optimization_df = df.copy()

            for item in self.opt_tree.get_children():
                self.opt_tree.delete(item)

            show_df = df.head(min(40, df.shape[0])).copy()
            for _, row in show_df.iterrows():
                vals = [row[c] for c in self.opt_tree["columns"]]
                vals = [f"40.0000" if isinstance(v, (int, float, np.floating)) else str(v) for v in vals]
                self.opt_tree.insert("", "end", values=vals)

            self._refresh_plot()
            self.status_var.set(f"Loaded saved NSGA-II front for Scenario_C_Q85.")
            self.notebook.select(self.tab_optimization)
        except Exception as e:
            messagebox.showerror("Front loading error", str(e))

    def _refresh_plot(self):
        self.ax.clear()
        if self.current_optimization_df is not None and self.current_optimization_df.shape[0] > 0:
            sc = self.ax.scatter(
                self.current_optimization_df["Concrete_Volume_m3"],
                self.current_optimization_df["Total_Steel_Mass_kg"],
                c=self.current_optimization_df["P_rob_kN"],
                cmap="viridis",
                s=70,
                edgecolor="black",
                alpha=0.85
            )
            self.ax.set_title("Optimization Trade-Off Front")
            self.ax.set_xlabel("Concrete_Volume_m3")
            self.ax.set_ylabel("Total_Steel_Mass_kg")
            self.fig.colorbar(sc, ax=self.ax, label="P_rob_kN")
        self.fig.tight_layout()
        self.canvas.draw()

    def _load_validation_cases(self):
        txt = []
        txt.append(f"Validation-ready representative solutions from NSGA-II
")
        if isinstance(VALIDATION_CASES_DF, pd.DataFrame) and VALIDATION_CASES_DF.shape[0] > 0:
            for _, row in VALIDATION_CASES_DF.iterrows():
                txt.append(
                    f"{row['Validation_Case_ID']} | {row['Representative_Type']} | "
                    f"Mu={row['Mu_kN']:.2f} kN | Sigma={row['Sigma_kN']:.2f} kN | "
                    f"P_rob={row['P_rob_kN']:.2f} kN"
                )
        else:
            txt.append("No validation cases bundled.")
        self.validation_text.delete("1.0", tk.END)
        self.validation_text.insert(tk.END, "\n".join(txt))

    def load_representative_case(self):
        try:
            if not isinstance(REPRESENTATIVE_SOLUTIONS_DF, pd.DataFrame) or REPRESENTATIVE_SOLUTIONS_DF.shape[0] == 0:
                messagebox.showwarning("No cases", "Representative solution set is empty.")
                return
            row = REPRESENTATIVE_SOLUTIONS_DF.iloc[0]
            for k in DESIGN_VAR_ORDER:
                self.input_vars[k].set(str(float(row[k])))
            if "Scenario" in row.index:
                self.scenario_var.set(str(row["Scenario"]))
            self.status_var.set("Loaded first representative case into the input form.")
            self.notebook.select(self.tab_input)
        except Exception as e:
            messagebox.showerror("Load case error", str(e))

    def export_prediction(self):
        if self.current_prediction_df is None:
            messagebox.showwarning("Nothing to export", "Run a prediction first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv"), ("Excel", "*.xlsx")])
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() == ".xlsx":
            self.current_prediction_df.to_excel(p, index=False)
        else:
            self.current_prediction_df.to_csv(p, index=False)
        self.status_var.set(f"Prediction exported to {p}")

    def export_optimization(self):
        if self.current_optimization_df is None:
            messagebox.showwarning("Nothing to export", "Run optimization first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv"), ("Excel", "*.xlsx")])
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() == ".xlsx":
            self.current_optimization_df.to_excel(p, index=False)
        else:
            self.current_optimization_df.to_csv(p, index=False)
        self.status_var.set(f"Optimization front exported to {p}")

def main():
    root = tk.Tk()
    app = RCBeamGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
