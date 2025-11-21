# ==========================================================
#  Enhanced Air Quality Dashboard
#  Real-Time Air Quality Monitoring with Advanced Features
#  Developed by RAJ SHARMA - Enhanced Version
# ==========================================================

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation
import seaborn as sns
import datetime
import threading
import random
import csv
import os
import smtplib
import ssl
from email.message import EmailMessage
import pyttsx3
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from PIL import Image, ImageTk, ImageDraw
import speech_recognition as sr


sns.set_style("whitegrid")

class AirQualityDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("🌍 Advanced Air Quality Monitoring Dashboard")
        self.root.geometry("1600x900")
        self.root.configure(bg="#1e1e2e")

        self.model = None
        self.scaler = None
        self.history_data = []
        self.live_simulation_running = False
        self.current_dataset = None
        self.tts_engine = pyttsx3.init()
        self.animation = None

        self.fields = ['Temperature(°C)', 'Humidity(%)', 'PM2.5(µg/m³)', 'PM10(µg/m³)',
                       'CO(ppm)', 'NO2(ppb)', 'SO2(ppb)', 'O3(ppb)']

        self.setup_ui()

    def setup_ui(self):
        main_container = tk.Frame(self.root, bg="#1e1e2e")
        main_container.pack(fill="both", expand=True, padx=10, pady=10)

        self.create_header(main_container)

        content_frame = tk.Frame(main_container, bg="#1e1e2e")
        content_frame.pack(fill="both", expand=True)

        self.create_left_panel(content_frame)
        self.create_center_panel(content_frame)
        self.create_right_panel(content_frame)

    def create_header(self, parent):
        header = tk.Frame(parent, bg="#2d2d44", height=80)
        header.pack(fill="x", pady=(0, 10))
        header.pack_propagate(False)

        title = tk.Label(header, text="🌍 AIR QUALITY MONITORING SYSTEM",
                        font=("Arial", 28, "bold"), bg="#2d2d44", fg="#00ff88")
        title.pack(pady=20)

    def create_left_panel(self, parent):
        left = tk.Frame(parent, bg="#2d2d44", width=350)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        canvas = tk.Canvas(left, bg="#2d2d44", highlightthickness=0)
        scrollbar = ttk.Scrollbar(left, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg="#2d2d44")

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        tk.Label(scrollable_frame, text="📊 DATA & MODEL MANAGEMENT",
                font=("Arial", 14, "bold"), bg="#2d2d44", fg="#00ff88").pack(pady=10)

        btn_style = {"font": ("Arial", 10, "bold"), "bg": "#3d3d5c", "fg": "white",
                    "activebackground": "#00ff88", "activeforeground": "black",
                    "bd": 0, "padx": 10, "pady": 8, "cursor": "hand2"}

        buttons = [
            ("📁 Load Dataset", self.load_dataset),
            ("🧠 Load Model", self.load_model),
            ("🎯 Train New Model", self.train_model_dialog),
            ("💾 Save Current Model", self.save_model),
        ]

        for text, command in buttons:
            btn = tk.Button(scrollable_frame, text=text, command=command, **btn_style)
            btn.pack(fill="x", padx=10, pady=3)

        tk.Label(scrollable_frame, text="🔬 SENSOR INPUT VALUES",
                font=("Arial", 14, "bold"), bg="#2d2d44", fg="#00ff88").pack(pady=(20, 10))

        self.entries = {}
        for field in self.fields:
            frame = tk.Frame(scrollable_frame, bg="#2d2d44")
            frame.pack(fill="x", padx=10, pady=3)

            tk.Label(frame, text=field + ":", font=("Arial", 9),
                    bg="#2d2d44", fg="white", width=18, anchor="w").pack(side="left")

            entry = tk.Entry(frame, font=("Arial", 10), bg="#3d3d5c", fg="white",
                           insertbackground="white", bd=2, relief="flat")
            entry.pack(side="right", fill="x", expand=True)
            self.entries[field] = entry

        self.result_label = tk.Label(scrollable_frame, text="Ready",
                                     font=("Arial", 14, "bold"), bg="#2d2d44", fg="#00ff88")
        self.result_label.pack(pady=15)

        self.status_label = tk.Label(scrollable_frame, text="STATUS: Idle",
                                     font=("Arial", 11), bg="#2d2d44", fg="#00aaff")
        self.status_label.pack(pady=5)

        tk.Label(scrollable_frame, text="⚡ ACTIONS",
                font=("Arial", 14, "bold"), bg="#2d2d44", fg="#00ff88").pack(pady=(20, 10))

        action_buttons = [
            ("🔍 Predict AQI", self.predict_aqi, "#00aa44"),
            ("▶️ Start Live Simulation", self.start_simulation, "#0088ff"),
            ("⏹ Stop Simulation", self.stop_simulation, "#ff4444"),
            ("📁 Export CSV", self.export_csv, "#ff8800"),
            ("📤 Email Report", self.send_email_popup, "#aa00ff"),
            ("🔊 Speak Result", self.speak_result, "#ff00aa"),
            ("🎤 Voice Command", self.voice_command_listener, "#00aaff"),
        ]

        for text, command, color in action_buttons:
            btn = tk.Button(scrollable_frame, text=text, command=command,
                          font=("Arial", 10, "bold"), bg=color, fg="white",
                          activebackground="white", activeforeground=color,
                          bd=0, padx=10, pady=8, cursor="hand2")
            btn.pack(fill="x", padx=10, pady=3)

    def create_center_panel(self, parent):
        center = tk.Frame(parent, bg="#1e1e2e")
        center.pack(side="left", fill="both", expand=True, padx=(0, 10))

        notebook = ttk.Notebook(center)
        notebook.pack(fill="both", expand=True)

        style = ttk.Style()
        style.theme_use('default')
        style.configure('TNotebook', background="#1e1e2e", borderwidth=0)
        style.configure('TNotebook.Tab', background="#2d2d44", foreground="white",
                       padding=[20, 10], font=("Arial", 10, "bold"))
        style.map('TNotebook.Tab', background=[('selected', '#00ff88')],
                 foreground=[('selected', 'black')])

        self.tab_time_series = tk.Frame(notebook, bg="#2d2d44")
        self.tab_pie = tk.Frame(notebook, bg="#2d2d44")
        self.tab_bar = tk.Frame(notebook, bg="#2d2d44")
        self.tab_heatmap = tk.Frame(notebook, bg="#2d2d44")

        notebook.add(self.tab_time_series, text="📈 Time Series")
        notebook.add(self.tab_pie, text="🥧 Distribution")
        notebook.add(self.tab_bar, text="📊 Bar Chart")
        notebook.add(self.tab_heatmap, text="🔥 Heatmap")

        self.setup_time_series_plot()
        self.setup_pie_chart()
        self.setup_bar_chart()
        self.setup_heatmap()

    def create_right_panel(self, parent):
        right = tk.Frame(parent, bg="#2d2d44", width=350)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="📊 STATISTICS", font=("Arial", 16, "bold"),
                bg="#2d2d44", fg="#00ff88").pack(pady=10)

        self.stats_frame = tk.Frame(right, bg="#2d2d44")
        self.stats_frame.pack(fill="both", expand=True, padx=10)

        self.create_stat_card("Total Predictions", "0", "📈")
        self.create_stat_card("Current AQI", "N/A", "🌡️")
        self.create_stat_card("Avg PM2.5", "0.0", "💨")
        self.create_stat_card("Status", "Idle", "⚡")

        tk.Label(right, text="📜 RECENT HISTORY", font=("Arial", 12, "bold"),
                bg="#2d2d44", fg="#00ff88").pack(pady=(20, 10))

        history_frame = tk.Frame(right, bg="#3d3d5c")
        history_frame.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.history_text = tk.Text(history_frame, font=("Courier", 9), bg="#3d3d5c",
                                    fg="white", height=15, wrap="word", bd=0)
        history_scroll = ttk.Scrollbar(history_frame, command=self.history_text.yview)
        self.history_text.configure(yscrollcommand=history_scroll.set)

        self.history_text.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        history_scroll.pack(side="right", fill="y")

    def create_stat_card(self, title, value, icon):
        card = tk.Frame(self.stats_frame, bg="#3d3d5c", bd=2, relief="raised")
        card.pack(fill="x", pady=5)

        tk.Label(
        card, text=f"{icon} {title}",
        font=("Arial", 10), bg="#3d3d5c", fg="#aaaaaa"
        ).pack(pady=(5, 0))

        label = tk.Label(
        card, text=value,
        font=("Arial", 16, "bold"), bg="#3d3d5c", fg="#00ff88"
        )
        label.pack(pady=(0, 5))

    # 🔧 Use explicit mappings to ensure consistent names
        mapping = {
        "Total Predictions": "total_predictions",
        "Current AQI": "current_aqi",
        "Avg PM2.5": "avg_pm25",
        "Status": "status"
        }

        key = mapping.get(title, title.lower().replace(" ", "_"))
        setattr(self, f"stat_{key}", label)


    def setup_time_series_plot(self):
        self.fig_ts, self.ax_ts = plt.subplots(figsize=(8, 5), facecolor="#2d2d44")
        self.ax_ts.set_facecolor("#1e1e2e")
        self.canvas_ts = FigureCanvasTkAgg(self.fig_ts, master=self.tab_time_series)
        self.canvas_ts.get_tk_widget().pack(fill="both", expand=True)

    def setup_pie_chart(self):
        self.fig_pie, self.ax_pie = plt.subplots(figsize=(8, 5), facecolor="#2d2d44")
        self.ax_pie.set_facecolor("#2d2d44")
        self.canvas_pie = FigureCanvasTkAgg(self.fig_pie, master=self.tab_pie)
        self.canvas_pie.get_tk_widget().pack(fill="both", expand=True)

    def setup_bar_chart(self):
        self.fig_bar, self.ax_bar = plt.subplots(figsize=(8, 5), facecolor="#2d2d44")
        self.ax_bar.set_facecolor("#1e1e2e")
        self.canvas_bar = FigureCanvasTkAgg(self.fig_bar, master=self.tab_bar)
        self.canvas_bar.get_tk_widget().pack(fill="both", expand=True)

    def setup_heatmap(self):
        self.fig_heat, self.ax_heat = plt.subplots(figsize=(8, 5), facecolor="#2d2d44")
        self.canvas_heat = FigureCanvasTkAgg(self.fig_heat, master=self.tab_heatmap)
        self.canvas_heat.get_tk_widget().pack(fill="both", expand=True)

    def load_dataset(self):
        filepath = filedialog.askopenfilename(
            title="Select Dataset",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filepath:
            try:
                self.current_dataset = pd.read_csv(filepath)
                messagebox.showinfo("Success", f"Dataset loaded successfully!\nRows: {len(self.current_dataset)}")
                self.speak(f"Dataset loaded with {len(self.current_dataset)} rows")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load dataset: {e}")

    def load_model(self):
        model_path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("PKL files", "*.pkl"), ("All files", "*.*")]
        )
        if model_path:
            try:
                self.model = joblib.load(model_path)

                scaler_path = filedialog.askopenfilename(
                    title="Select Scaler File",
                    filetypes=[("PKL files", "*.pkl"), ("All files", "*.*")]
                )
                if scaler_path:
                    self.scaler = joblib.load(scaler_path)
                    messagebox.showinfo("Success", "Model and scaler loaded successfully!")
                    self.speak("Model loaded successfully")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load model: {e}")

    def train_model_dialog(self):
        if self.current_dataset is None:
            messagebox.showwarning("Warning", "Please load a dataset first!")
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("🎯 Train New Model")
        dialog.geometry("500x400")
        dialog.configure(bg="#2d2d44")
        dialog.grab_set()

        tk.Label(dialog, text="Model Training Configuration", font=("Arial", 16, "bold"),
                bg="#2d2d44", fg="#00ff88").pack(pady=20)

        frame = tk.Frame(dialog, bg="#2d2d44")
        frame.pack(pady=20)

        tk.Label(frame, text="Target Column:", bg="#2d2d44", fg="white").grid(row=0, column=0, pady=10, sticky="w")
        target_var = tk.StringVar()
        target_combo = ttk.Combobox(frame, textvariable=target_var, values=list(self.current_dataset.columns), width=30)
        target_combo.grid(row=0, column=1, pady=10, padx=10)

        tk.Label(frame, text="Test Size:", bg="#2d2d44", fg="white").grid(row=1, column=0, pady=10, sticky="w")
        test_size_var = tk.StringVar(value="0.2")
        tk.Entry(frame, textvariable=test_size_var, width=32).grid(row=1, column=1, pady=10, padx=10)

        tk.Label(frame, text="N Estimators:", bg="#2d2d44", fg="white").grid(row=2, column=0, pady=10, sticky="w")
        n_estimators_var = tk.StringVar(value="150")
        tk.Entry(frame, textvariable=n_estimators_var, width=32).grid(row=2, column=1, pady=10, padx=10)

        progress_label = tk.Label(dialog, text="", font=("Arial", 10), bg="#2d2d44", fg="#00aaff")
        progress_label.pack(pady=10)

        def train():
            try:
                progress_label.config(text="Training in progress...")
                dialog.update()

                target = target_var.get()
                test_size = float(test_size_var.get())
                n_est = int(n_estimators_var.get())

                X = self.current_dataset[self.fields]
                y = self.current_dataset[target]

                y_encoded = y.astype('category').cat.codes

                self.scaler = StandardScaler()
                X_scaled = self.scaler.fit_transform(X)

                X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=test_size, random_state=42)

                self.model = RandomForestClassifier(n_estimators=n_est, random_state=42)
                self.model.fit(X_train, y_train)

                y_pred = self.model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)

                messagebox.showinfo("Success", f"Model trained successfully!\nAccuracy: {accuracy:.2%}")
                self.speak(f"Model trained with {accuracy:.0%} accuracy")
                dialog.destroy()

            except Exception as e:
                messagebox.showerror("Error", f"Training failed: {e}")
                progress_label.config(text="Training failed!")

        tk.Button(dialog, text="🚀 Start Training", command=train,
                 font=("Arial", 12, "bold"), bg="#00aa44", fg="white",
                 padx=20, pady=10, cursor="hand2").pack(pady=20)

    def save_model(self):
        if self.model is None:
            messagebox.showwarning("Warning", "No model to save!")
            return

        model_path = filedialog.asksaveasfilename(
            title="Save Model",
            defaultextension=".pkl",
            filetypes=[("PKL files", "*.pkl")]
        )
        if model_path:
            joblib.dump(self.model, model_path)

            scaler_path = model_path.replace(".pkl", "_scaler.pkl")
            if self.scaler:
                joblib.dump(self.scaler, scaler_path)

            messagebox.showinfo("Success", "Model and scaler saved successfully!")
            self.speak("Model saved")

    def predict_aqi(self):
        if self.model is None or self.scaler is None:
            messagebox.showwarning("Warning", "Please load a model first!")
            return

        try:
            values = [float(self.entries[f].get()) for f in self.fields]
            X = pd.DataFrame([values], columns=self.fields)
            X_scaled = self.scaler.transform(X)
            prediction = self.model.predict(X_scaled)[0]

            category_mapping = ['Good', 'Moderate', 'Unhealthy for Sensitive Groups',
                              'Unhealthy', 'Very Unhealthy', 'Hazardous']
            predicted_label = category_mapping[prediction] if prediction < len(category_mapping) else "Unknown"

            color_map = {
                'Good': '#00ff88', 'Moderate': '#ffaa00',
                'Unhealthy for Sensitive Groups': '#ff8800',
                'Unhealthy': '#ff4444', 'Very Unhealthy': '#aa0000',
                'Hazardous': '#880000'
            }

            self.result_label.config(text=f"AQI: {predicted_label}",
                                    fg=color_map.get(predicted_label, '#00ff88'))

            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            row = [timestamp] + values + [predicted_label]
            self.history_data.append(row)

            self.update_stats()
            self.update_all_plots()
            self.add_history_entry(timestamp, predicted_label)

        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {e}")

    def update_stats(self):
        if self.history_data:
            self.stat_total_predictions.config(text=str(len(self.history_data)))
            self.stat_current_aqi.config(text=self.history_data[-1][-1])

            df = pd.DataFrame(self.history_data, columns=['Timestamp'] + self.fields + ['Predicted AQI'])
            avg_pm25 = df['PM2.5(µg/m³)'].astype(float).mean()
            self.stat_avg_pm25.config(text=f"{avg_pm25:.1f}")

            self.stat_status.config(text="Active" if self.live_simulation_running else "Idle")

    def add_history_entry(self, timestamp, result):
        self.history_text.insert("1.0", f"[{timestamp}] {result}\n")

    def update_all_plots(self):
        if not self.history_data:
            return

        df = pd.DataFrame(self.history_data, columns=['Timestamp'] + self.fields + ['Predicted AQI'])
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])

        self.ax_ts.clear()
        self.ax_ts.plot(df['Timestamp'], df['PM2.5(µg/m³)'], label='PM2.5', color='#ff4444', linewidth=2)
        self.ax_ts.plot(df['Timestamp'], df['PM10(µg/m³)'], label='PM10', color='#00aaff', linewidth=2)
        self.ax_ts.set_title("Particulate Matter Levels Over Time", color='white', fontsize=14, fontweight='bold')
        self.ax_ts.set_xlabel("Time", color='white')
        self.ax_ts.set_ylabel("Concentration (µg/m³)", color='white')
        self.ax_ts.legend(facecolor='#2d2d44', edgecolor='white', labelcolor='white')
        self.ax_ts.tick_params(colors='white')
        self.ax_ts.grid(True, alpha=0.3)
        plt.setp(self.ax_ts.xaxis.get_majorticklabels(), rotation=45)
        self.canvas_ts.draw()

        self.ax_pie.clear()
        aqi_counts = df['Predicted AQI'].value_counts()
        colors = ['#00ff88', '#ffaa00', '#ff8800', '#ff4444', '#aa0000', '#880000']
        self.ax_pie.pie(aqi_counts.values, labels=aqi_counts.index, autopct='%1.1f%%',
                       colors=colors[:len(aqi_counts)], textprops={'color': 'white', 'fontsize': 10})
        self.ax_pie.set_title("AQI Category Distribution", color='white', fontsize=14, fontweight='bold')
        self.canvas_pie.draw()

        self.ax_bar.clear()
        latest = df.iloc[-1]
        params = self.fields
        values = [latest[p] for p in params]
        colors_bar = ['#ff4444', '#00aaff', '#ffaa00', '#ff00aa', '#00ff88', '#aa00ff', '#ff8800', '#00ffff']
        bars = self.ax_bar.bar(range(len(params)), values, color=colors_bar[:len(params)])
        self.ax_bar.set_xticks(range(len(params)))
        self.ax_bar.set_xticklabels([p.split('(')[0] for p in params], rotation=45, ha='right', color='white')
        self.ax_bar.set_title("Current Sensor Readings", color='white', fontsize=14, fontweight='bold')
        self.ax_bar.set_ylabel("Value", color='white')
        self.ax_bar.tick_params(colors='white')
        self.ax_bar.grid(True, alpha=0.3, axis='y')
        self.canvas_bar.draw()

        if len(df) > 1:
            self.ax_heat.clear()
            corr_data = df[self.fields].astype(float).tail(10)
            if len(corr_data) > 1:
                corr = corr_data.corr()
                sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                           ax=self.ax_heat, cbar_kws={'label': 'Correlation'},
                           square=True, linewidths=1, linecolor='white')
                self.ax_heat.set_title("Parameter Correlation Heatmap", color='white', fontsize=14, fontweight='bold')
                self.ax_heat.tick_params(colors='white')
                for text in self.ax_heat.texts:
                    text.set_color('black')
            self.canvas_heat.draw()

    def start_simulation(self):
        if self.model is None:
            messagebox.showwarning("Warning", "Please load a model first!")
            return

        self.live_simulation_running = True
        self.status_label.config(text="STATUS: Live Simulation Running", fg="#00ff88")
        self.speak("Starting live simulation")
        self.simulate_data()

    def simulate_data(self):
        if self.live_simulation_running:
            values = [
                random.uniform(15, 40),
                random.uniform(20, 90),
                random.uniform(10, 250),
                random.uniform(20, 300),
                random.uniform(0.1, 9),
                random.uniform(5, 200),
                random.uniform(2, 100),
                random.uniform(10, 150)
            ]

            for f, v in zip(self.fields, values):
                self.entries[f].delete(0, tk.END)
                self.entries[f].insert(0, f"{v:.2f}")

            self.predict_aqi()
            self.root.after(2000, self.simulate_data)

    def stop_simulation(self):
        self.live_simulation_running = False
        self.status_label.config(text="STATUS: Idle", fg="#00aaff")
        self.speak("Simulation stopped")

    def export_csv(self):
        if not self.history_data:
            messagebox.showwarning("Warning", "No data to export!")
            return

        filepath = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filepath:
            df = pd.DataFrame(self.history_data, columns=['Timestamp'] + self.fields + ['Predicted AQI'])
            df.to_csv(filepath, index=False)
            messagebox.showinfo("Success", f"Data exported successfully!")
            self.speak("Data exported")

    def send_email_popup(self):
        # Default email settings
        EMAIL_HOST = 'smtp.gmail.com'
        EMAIL_PORT = 587
        EMAIL_USE_TLS = True
        EMAIL_HOST_USER = 'rajsharma63829@gmail.com'
        EMAIL_HOST_PASSWORD = 'imnc lvfs tylq vbao'  # ⚠️ App password, not normal Gmail password

        popup = tk.Toplevel(self.root)
        popup.title("📤 Send Email Report")
        popup.geometry("450x300")
        popup.configure(bg="#2d2d44")
        popup.grab_set()

        tk.Label(
            popup, text="📧 Send Air Quality Report",
            font=("Arial", 16, "bold"), bg="#2d2d44", fg="#00ff88"
        ).pack(pady=20)

        fields_frame = tk.Frame(popup, bg="#2d2d44")
        fields_frame.pack(pady=10)

        # Only receiver email field needed
        tk.Label(fields_frame, text="Receiver Email:", bg="#2d2d44", fg="white").grid(
            row=0, column=0, sticky="w", pady=5
        )
        receiver = tk.Entry(fields_frame, width=35, bg="#3d3d5c", fg="white")
        receiver.grid(row=0, column=1, pady=5, padx=10)

        def send():
            try:
                if not receiver.get().strip():
                    messagebox.showwarning("Warning", "Please enter the receiver's email!")
                    return

                # Save current history as CSV
                df = pd.DataFrame(self.history_data, columns=['Timestamp'] + self.fields + ['Predicted AQI'])
                csv_file = "air_quality_report.csv"
                df.to_csv(csv_file, index=False)

                # Compose message
                msg = EmailMessage()
                msg['From'] = EMAIL_HOST_USER
                msg['To'] = receiver.get()
                msg['Subject'] = "🌍 Air Quality Monitoring Report"
                msg.set_content("Attached is the latest Air Quality Monitoring report from the system.")

                with open(csv_file, 'rb') as f:
                    msg.add_attachment(
                        f.read(), maintype='application',
                        subtype='octet-stream', filename=csv_file
                    )

                # Send email using Gmail’s TLS
                context = ssl.create_default_context()
                with smtplib.SMTP(EMAIL_HOST, EMAIL_PORT) as server:
                    server.starttls(context=context)
                    server.login(EMAIL_HOST_USER, EMAIL_HOST_PASSWORD)
                    server.send_message(msg)

                messagebox.showinfo("Success", "✅ Email sent successfully!")
                self.speak("Email sent successfully")
                popup.destroy()

            except Exception as e:
                messagebox.showerror("Error", f"Failed to send email:\n{e}")
                self.speak("Email sending failed")

        tk.Button(
            popup, text="📤 Send Email", command=send,
            font=("Arial", 12, "bold"), bg="#00aa44", fg="white",
            padx=20, pady=10, cursor="hand2"
        ).pack(pady=20)

    def speak(self, text: str):
        def _speak():
            try:
                engine = pyttsx3.init()
                engine.setProperty('rate', 170)
                engine.setProperty('volume', 1.0)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception as e:
                print(f"TTS Error: {e}")

        threading.Thread(target=_speak, daemon=True).start()

    def speak_result(self):
        result_text = self.result_label.cget("text")
        if result_text and result_text != "Ready":
            self.speak(result_text)
        else:
            self.speak("No prediction available")

    def voice_command_listener(self):
        recognizer = sr.Recognizer()
        mic = sr.Microphone()

        self.speak("Voice command mode activated. Say a command anytime.")
        self.status_label.config(text="STATUS: Voice Mode Active", fg="#ffaa00")

        def listen_loop():
            while True:
                try:
                    with mic as source:
                        recognizer.adjust_for_ambient_noise(source)
                        print("🎤 Listening for command...")
                        audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)

                    command = recognizer.recognize_google(audio, language="en-IN").lower()
                    print("🗣️ You said:", command)

                    if "predict" in command:
                        self.speak("Predicting air quality")
                        self.predict_aqi()
                    elif "start" in command:
                        self.speak("Starting simulation")
                        self.start_simulation()
                    elif "stop" in command:
                        self.speak("Stopping simulation")
                        self.stop_simulation()
                    elif "speak" in command:
                        self.speak_result()
                    elif "email" in command or "send report" in command:
                        self.speak("Opening email report window")
                        self.send_email_popup()
                    elif "exit" in command or "quit" in command:
                        self.speak("Exiting voice mode")
                        self.status_label.config(text="STATUS: Idle", fg="#00aaff")
                        break
                    else:
                        self.speak("Sorry, I did not understand that command.")

                except sr.WaitTimeoutError:
                    continue
                except sr.UnknownValueError:
                    self.speak("Could not understand. Please try again.")
                except Exception as e:
                    print("Voice error:", e)
                    self.speak("Error in voice recognition.")
                    break

        threading.Thread(target=listen_loop, daemon=True).start()



if __name__ == "__main__":
    root = tk.Tk()
    app = AirQualityDashboard(root)
    root.mainloop()
