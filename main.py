import os
import re
import time
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_breusch_godfrey
from statsmodels.stats.stattools import jarque_bera, durbin_watson

from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.button import Button
from kivy.uix.dropdown import DropDown
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput
from kivy.uix.scrollview import ScrollView
from kivy.uix.popup import Popup
from kivy.uix.filechooser import FileChooserListView
from kivy.uix.image import Image
from kivy.uix.splitter import Splitter
from kivy.metrics import dp
from kivy.graphics import Color, Rectangle, Line

if os.path.exists("/storage/emulated/0"):
    DATA_FOLDER = "/storage/emulated/0/MyStata"
else:
    DATA_FOLDER = os.path.join(os.path.expanduser("~"), "MyStata")

GRAPH_FOLDER = os.path.join(DATA_FOLDER, "graphs")


class DesktopButton(Button):
    """Flat desktop-style button with subtle border and crisp typography."""

    def __init__(self, bg=(0.94, 0.95, 0.96, 1), border_color=(0.76, 0.79, 0.83, 1), **kwargs):
        super().__init__(**kwargs)
        self.background_normal = ""
        self.background_down = ""
        self.background_color = bg
        self._border_color = border_color

        with self.canvas.after:
            Color(*self._border_color)
            self._border_line = Line(rectangle=(self.x, self.y, self.width, self.height), width=1)

        self.bind(pos=self._update_border, size=self._update_border)

    def _update_border(self, *_):
        self._border_line.rectangle = (self.x, self.y, self.width, self.height)


class DaniStataApp(App):

    def build(self):
        os.makedirs(DATA_FOLDER, exist_ok=True)
        os.makedirs(GRAPH_FOLDER, exist_ok=True)

        self.data = None
        self.dataset_name = ""
        self.model = None
        self.model_y = None
        self.model_x = []
        self.model_sample = None
        self.history = []
        self.history_index = 0
        self.result_blocks = []
        self.do_file_path = ""
        self.active_workspace_tab = "Results"
        self.selected_variable = None
        self._last_var_tap = {"name": None, "time": 0.0}

        Window.clearcolor = (0.82, 0.85, 0.89, 1)
        Window.softinput_mode = "below_target"
        Window.bind(on_key_down=self.on_key_down)
        Window.bind(keyboard_height=self._on_keyboard_height)

        self._base_padding = [dp(3), dp(3), dp(3), dp(3)]
        root = BoxLayout(orientation="vertical", padding=tuple(self._base_padding), spacing=dp(2))
        self.root_layout = root

        # 1. TOP TITLE BAR
        header = BoxLayout(size_hint_y=None, height=dp(30), padding=(dp(6), 0))
        with header.canvas.before:
            Color(0.13, 0.25, 0.40, 1)
            header._bg = Rectangle(pos=header.pos, size=header.size)
        header.bind(
            pos=lambda w, v: setattr(w._bg, "pos", v),
            size=lambda w, v: setattr(w._bg, "size", v),
        )

        title_lbl = Label(
            text="Dani stata/MP 24.0 — Offline Econometrics & Data Analysis",
            bold=True,
            font_size="13sp",
            halign="left",
            valign="middle",
            color=(1, 1, 1, 1),
        )
        title_lbl.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0], None)))
        header.add_widget(title_lbl)

        self.dataset_label = Label(
            text="No dataset loaded",
            font_size="11sp",
            halign="right",
            valign="middle",
            color=(0.86, 0.92, 0.98, 1),
        )
        self.dataset_label.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0], None)))
        header.add_widget(self.dataset_label)
        root.add_widget(header)

        # 2. DESKTOP MENU BAR
        menu_shell = BoxLayout(size_hint_y=None, height=dp(28), padding=(dp(2), 0))
        with menu_shell.canvas.before:
            Color(0.93, 0.94, 0.95, 1)
            menu_shell._menu_bg = Rectangle(pos=menu_shell.pos, size=menu_shell.size)
        menu_shell.bind(
            pos=lambda w, v: setattr(w._menu_bg, "pos", v),
            size=lambda w, v: setattr(w._menu_bg, "size", v),
        )

        menu_scroll = ScrollView(
            size_hint_y=None,
            height=dp(28),
            do_scroll_x=True,
            do_scroll_y=False,
            bar_width=dp(2),
        )
        menu_row = BoxLayout(size_hint=(None, 1), spacing=dp(1))
        menu_row.bind(minimum_width=menu_row.setter("width"))

        menu_definitions = {
            "File": [
                ("New dataset (clear)", lambda: self.execute_command("clear")),
                ("Open dataset...         Ctrl+O", self.open_dataset),
                ("Save dataset            Ctrl+S", self.save_dataset),
                ("Save As / Export...", self.save_dataset),
                ("Open Do-file Editor     Ctrl+9", self.open_do_file_editor),
                ("Open Do-file...", self.open_do_file),
                ("Save Do-file", self.save_do_file),
                ("Exit", self.stop),
            ],
            "Edit": [
                ("Copy current command", self.copy_command),
                ("Clear Results window", lambda: self.execute_command("cls")),
                ("Focus Review panel", lambda: self.show_tab("Review")),
            ],
            "Data": [
                ("Describe data", lambda: self.execute_command("describe")),
                ("Summarize data", lambda: self.execute_command("summarize")),
                ("Codebook", lambda: self.execute_command("codebook")),
                ("List observations", lambda: self.execute_command("list")),
                ("Browse / Edit data", self.show_data_editor),
                ("Variables panel", lambda: self.show_tab("Variables")),
                ("Properties panel", lambda: self.show_tab("Properties")),
                ("Count observations", lambda: self.execute_command("count")),
                ("Clear dataset", lambda: self.execute_command("clear")),
            ],
            "Graphics": [
                ("Twoway graph...", self.twoway_dialog),
                ("Histogram...", lambda: self.graph_dialog("histogram")),
                ("Scatter plot...", lambda: self.graph_dialog("scatter")),
                ("Line graph...", lambda: self.graph_dialog("line")),
                ("Actual vs fitted (avplot)", lambda: self.execute_command("avplot")),
                ("Residual vs fitted (rvfplot)", lambda: self.execute_command("rvfplot")),
            ],
            "Statistics": [
                ("Summary statistics", lambda: self.execute_command("summarize")),
                ("Detailed descriptive stats", lambda: self.execute_command("summarize, detail")),
                ("Frequency table (tabulate)...", self.tabulate_dialog),
                ("Correlations...", self.correlate_dialog),
                ("Linear regression (OLS)...", self.regression_dialog),
                ("Postestimation: Predict...", self.predict_dialog),
                ("Variance inflation factor (VIF)", lambda: self.execute_command("estat vif")),
                ("Normality test (Jarque-Bera)", lambda: self.execute_command("estat normality")),
                ("Heteroskedasticity (Breusch-Pagan)", lambda: self.execute_command("estat hettest")),
                ("Autocorrelation (Durbin-Watson)", lambda: self.execute_command("estat dw")),
            ],
            "User": [
                ("Do-file Editor...", self.open_do_file_editor),
                ("Run Do-file             Ctrl+R", self.run_do_file),
            ],
            "Window": [
                ("Results", lambda: self.show_tab("Results")),
                ("Data Editor", lambda: self.show_tab("Data Editor")),
                ("Do-file Editor", lambda: self.show_tab("Do-file Editor")),
                ("Review", lambda: self.show_tab("Review")),
                ("Variables", lambda: self.show_tab("Variables")),
                ("Properties", lambda: self.show_tab("Properties")),
                ("Command", lambda: self.show_tab("Command")),
            ],
            "Help": [
                ("Command reference       F1", lambda: self.execute_command("help")),
                ("Keyboard shortcuts", self.shortcuts_dialog),
                ("About Dani stata", self.about_dialog),
            ],
        }

        for menu_name, items in menu_definitions.items():
            menu_button = Button(
                text=menu_name,
                size_hint=(None, 1),
                width=dp(72),
                font_size="12sp",
                color=(0.10, 0.12, 0.15, 1),
                background_normal="",
                background_down="",
                background_color=(0.93, 0.94, 0.95, 1),
            )

            dropdown = DropDown(
                auto_width=False,
                width=dp(275),
                max_height=Window.height * 0.78,
                scroll_type=["bars", "content"],
                bar_width=dp(4),
            )

            for item_text, action in items:
                item_button = DesktopButton(
                    text=item_text,
                    size_hint_y=None,
                    height=dp(34),
                    font_size="12sp",
                    halign="left",
                    valign="middle",
                    color=(0.08, 0.10, 0.12, 1),
                    bg=(0.98, 0.98, 0.99, 1),
                    border_color=(0.88, 0.90, 0.92, 1),
                )
                item_button.bind(
                    size=lambda inst, val: setattr(inst, "text_size", (val[0] - dp(16), None))
                )

                def choose_action(_button, fn=action, dd=dropdown):
                    dd.dismiss()
                    try:
                        fn()
                    except Exception as exc:
                        self.set_output("Menu action error", str(exc), is_error=True)

                item_button.bind(on_release=choose_action)
                dropdown.add_widget(item_button)

            menu_button.bind(on_release=lambda btn, dd=dropdown: dd.open(btn))
            menu_row.add_widget(menu_button)

        menu_scroll.add_widget(menu_row)
        menu_shell.add_widget(menu_scroll)
        root.add_widget(menu_shell)

        # 3. DESKTOP TOOLBAR
        toolbar_scroll = ScrollView(
            size_hint_y=None,
            height=dp(36),
            do_scroll_x=True,
            do_scroll_y=False,
            bar_width=dp(2),
        )
        toolbar_row = BoxLayout(size_hint=(None, 1), spacing=dp(3), padding=(dp(2), dp(2)))
        toolbar_row.bind(minimum_width=toolbar_row.setter("width"))

        toolbar_items = [
            ("Open", self.open_dataset),
            ("Save", self.save_dataset),
            ("|", None),
            ("Do-file", self.open_do_file_editor),
            ("Run Do", self.run_do_file),
            ("|", None),
            ("Data Editor", self.show_data_editor),
            ("Describe", lambda *_: self.execute_command("describe")),
            ("Summarize", lambda *_: self.execute_command("summarize")),
            ("Tabulate", self.tabulate_dialog),
            ("Correlate", self.correlate_dialog),
            ("Regress", self.regression_dialog),
            ("Predict", self.predict_dialog),
            ("|", None),
            ("Twoway", self.twoway_dialog),
            ("Histogram", lambda *_: self.graph_dialog("histogram")),
            ("Scatter", lambda *_: self.graph_dialog("scatter")),
            ("Line", lambda *_: self.graph_dialog("line")),
            ("|", None),
            ("Clear Results", lambda *_: self.execute_command("cls")),
            ("Help", lambda *_: self.execute_command("help")),
        ]

        for label, fn in toolbar_items:
            if label == "|":
                toolbar_row.add_widget(
                    Label(text="|", size_hint_x=None, width=dp(10), color=(0.65, 0.68, 0.72, 1))
                )
                continue

            btn = DesktopButton(
                text=label,
                size_hint_x=None,
                width=dp(82),
                font_size="11sp",
                color=(0.10, 0.14, 0.18, 1),
                bg=(0.95, 0.96, 0.97, 1),
            )
            btn.bind(on_release=fn)
            toolbar_row.add_widget(btn)

        toolbar_scroll.add_widget(toolbar_row)
        root.add_widget(toolbar_scroll)

        # 4. RESIZABLE STATA WORKSPACE
        self.workspace_scroll = ScrollView(do_scroll_x=True, do_scroll_y=False, bar_width=dp(4))
        self.workspace = BoxLayout(
            orientation="horizontal",
            size_hint=(None, 1),
            spacing=dp(2),
            padding=dp(2),
        )

        def sync_workspace_width(*_):
            self.workspace.width = max(Window.width - dp(6), dp(960))

        sync_workspace_width()
        Window.bind(size=sync_workspace_width)

        # LEFT PANEL: REVIEW
        self.review_splitter = Splitter(
            sizable_from="right",
            size_hint=(None, 1),
            width=dp(190),
            min_size=dp(110),
            max_size=dp(400),
            strip_size=dp(6),
        )
        self.review_box, self.review_content = self._make_panel(
            "Review", "No commands yet.", return_content=True
        )
        self.review_splitter.add_widget(self.review_box)
        self.workspace.add_widget(self.review_splitter)

        # CENTER PANEL: RESULTS / DATA EDITOR / DO-FILE EDITOR
        self.center_workspace = BoxLayout(orientation="vertical", size_hint=(1, 1), spacing=dp(2))

        self.workspace_tab_bar = BoxLayout(size_hint_y=None, height=dp(32), spacing=dp(2))
        self.workspace_tab_buttons = {}

        for tab_name in ["Results", "Data Editor", "Do-file Editor"]:
            tab_button = DesktopButton(
                text=tab_name,
                font_size="11sp",
                bold=True,
                bg=(0.84, 0.87, 0.91, 1),
                color=(0.10, 0.14, 0.18, 1),
            )
            tab_button.bind(
                on_release=lambda btn, name=tab_name: self.switch_workspace_tab(name)
            )
            self.workspace_tab_buttons[tab_name] = tab_button
            self.workspace_tab_bar.add_widget(tab_button)

        self.center_workspace.add_widget(self.workspace_tab_bar)

        self.results_view = BoxLayout(orientation="vertical", spacing=dp(2))
        self.results_box, self.panel_text = self._make_panel(
            "Results",
            "[b][color=#1a477a]Dani stata 24.0[/color][/b]\n"
            "Offline Econometrics & Data Management Workspace.\n"
            "Try: [b]regress y x[/b], [b]predict yhat, xb[/b], [b]predict ehat, resid[/b], "
            "or [b]twoway (scatter y x) (line yhat x)[/b].",
            markup=True,
        )
        self.results_scroll = self.results_box.children[0]
        self.results_view.add_widget(self.results_box)

        # GRAPH VIEWER
        self.graph_splitter = Splitter(
            sizable_from="top",
            size_hint_y=None,
            height=0,
            min_size=dp(140),
            max_size=dp(480),
            strip_size=dp(6),
        )
        self.graph_area = BoxLayout(orientation="vertical", padding=dp(3), spacing=dp(2))
        with self.graph_area.canvas.before:
            Color(0.96, 0.97, 0.98, 1)
            self.graph_area._bg = Rectangle(pos=self.graph_area.pos, size=self.graph_area.size)
        self.graph_area.bind(
            pos=lambda w, v: setattr(w._bg, "pos", v),
            size=lambda w, v: setattr(w._bg, "size", v),
        )

        graph_header = BoxLayout(size_hint_y=None, height=dp(26), spacing=dp(4))
        self.graph_title = Label(
            text="GRAPH VIEWER",
            bold=True,
            font_size="11sp",
            halign="left",
            color=(0.10, 0.22, 0.36, 1),
        )
        self.graph_title.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0], None)))
        graph_header.add_widget(self.graph_title)

        close_graph_btn = DesktopButton(
            text="Hide Graph", size_hint_x=None, width=dp(84), font_size="11sp"
        )
        close_graph_btn.bind(on_release=self.hide_graph)
        graph_header.add_widget(close_graph_btn)
        self.graph_area.add_widget(graph_header)

        self.graph_image = Image(allow_stretch=True, keep_ratio=True, size_hint=(1, 1))
        self.graph_area.add_widget(self.graph_image)
        self.graph_splitter.add_widget(self.graph_area)
        self.results_view.add_widget(self.graph_splitter)

        self.data_editor_view = BoxLayout(orientation="vertical")
        self.do_editor_view = BoxLayout(orientation="vertical")

        self.center_content = BoxLayout(orientation="vertical")
        self.center_workspace.add_widget(self.center_content)
        self.workspace.add_widget(self.center_workspace)

        # RIGHT PANEL: STATA-STYLE VARIABLES & PROPERTIES
        self.right_splitter = Splitter(
            sizable_from="left",
            size_hint=(None, 1),
            width=dp(260),
            min_size=dp(170),
            max_size=dp(460),
            strip_size=dp(6),
        )

        self.right_workspace = BoxLayout(orientation="vertical", spacing=dp(2))
        self.variables_box = self._build_variables_panel()
        self.right_workspace.add_widget(self.variables_box)

        self.properties_splitter = Splitter(
            sizable_from="top",
            size_hint_y=None,
            height=dp(215),
            min_size=dp(110),
            max_size=dp(420),
            strip_size=dp(6),
        )
        self.properties_box, self.properties_text = self._make_panel(
            "Properties", "No dataset loaded."
        )
        self.properties_splitter.add_widget(self.properties_box)
        self.right_workspace.add_widget(self.properties_splitter)

        self.right_splitter.add_widget(self.right_workspace)
        self.workspace.add_widget(self.right_splitter)

        self.workspace_scroll.add_widget(self.workspace)
        root.add_widget(self.workspace_scroll)

        self.switch_workspace_tab("Results")

        # 5. COMMAND DOCK
        command_panel = BoxLayout(
            orientation="vertical",
            size_hint_y=None,
            height=dp(64),
            padding=dp(4),
            spacing=dp(2),
        )
        with command_panel.canvas.before:
            Color(0.93, 0.94, 0.96, 1)
            command_panel._bg = Rectangle(pos=command_panel.pos, size=command_panel.size)
        command_panel.bind(
            pos=lambda w, v: setattr(w._bg, "pos", v),
            size=lambda w, v: setattr(w._bg, "size", v),
        )

        command_title = Label(
            text="Command",
            bold=True,
            size_hint_y=None,
            height=dp(18),
            font_size="11sp",
            halign="left",
            color=(0.12, 0.22, 0.34, 1),
        )
        command_title.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0], None)))
        command_panel.add_widget(command_title)

        command_bar = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(3))
        self.prev_command_btn = DesktopButton(text="◀", size_hint_x=None, width=dp(34))
        self.prev_command_btn.bind(on_release=self.previous_command)
        command_bar.add_widget(self.prev_command_btn)

        self.command_input = TextInput(
            hint_text="Enter Stata command...",
            multiline=False,
            size_hint_x=1,
            font_size="13sp",
            font_name="DroidSansMono",
            write_tab=False,
            background_color=(1, 1, 1, 1),
            foreground_color=(0.06, 0.08, 0.10, 1),
        )
        self.command_input.bind(on_text_validate=self.run_command)
        self.command_input.bind(focus=self._command_focus_changed)
        command_bar.add_widget(self.command_input)

        self.next_command_btn = DesktopButton(text="▶", size_hint_x=None, width=dp(34))
        self.next_command_btn.bind(on_release=self.next_command)
        command_bar.add_widget(self.next_command_btn)

        run_btn = DesktopButton(
            text="Execute",
            size_hint_x=None,
            width=dp(72),
            bold=True,
            bg=(0.16, 0.42, 0.72, 1),
            color=(1, 1, 1, 1),
        )
        run_btn.bind(on_release=self.run_command)
        command_bar.add_widget(run_btn)

        command_panel.add_widget(command_bar)
        root.add_widget(command_panel)

        # 6. BOTTOM STATUS BAR
        status_bar = BoxLayout(size_hint_y=None, height=dp(22), padding=(dp(6), 0))
        with status_bar.canvas.before:
            Color(0.88, 0.90, 0.92, 1)
            status_bar._bg = Rectangle(pos=status_bar.pos, size=status_bar.size)
        status_bar.bind(
            pos=lambda w, v: setattr(w._bg, "pos", v),
            size=lambda w, v: setattr(w._bg, "size", v),
        )

        self.status_left = Label(
            text=f"Working directory: {DATA_FOLDER}",
            font_size="10sp",
            halign="left",
            color=(0.18, 0.22, 0.26, 1),
        )
        self.status_left.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0], None)))

        self.status_right = Label(
            text="OFFLINE  |  Vars: 0  |  Obs: 0",
            font_size="10sp",
            halign="right",
            color=(0.12, 0.28, 0.45, 1),
        )
        self.status_right.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0], None)))

        status_bar.add_widget(self.status_left)
        status_bar.add_widget(self.status_right)
        root.add_widget(status_bar)

        self.update_history_buttons()
        self.refresh_dataset_panels()
        return root

    # =========================================================================
    # KEYBOARD HANDLING & VARIABLES / PROPERTIES WINDOWS
    # =========================================================================

    def _on_keyboard_height(self, _window, kb_height):
        if not hasattr(self, "root_layout"):
            return
        pad_bottom = (
            max(self._base_padding[3], kb_height + dp(4))
            if kb_height > 0
            else self._base_padding[3]
        )
        self.root_layout.padding = (
            self._base_padding[0],
            self._base_padding[1],
            self._base_padding[2],
            pad_bottom,
        )
        if kb_height > 0 and hasattr(self, "command_input") and self.command_input.focus:
            Clock.schedule_once(lambda *_: setattr(self.command_input, "focus", True), 0.05)

    def _command_focus_changed(self, _widget, focused):
        if focused:
            Window.softinput_mode = "below_target"
            self._on_keyboard_height(Window, Window.keyboard_height)

    def _build_variables_panel(self):
        container = BoxLayout(orientation="vertical", padding=dp(2), spacing=dp(1))
        with container.canvas.before:
            Color(0.98, 0.99, 1.0, 1)
            container._bg = Rectangle(pos=container.pos, size=container.size)
            Color(0.72, 0.76, 0.80, 1)
            container._border = Line(
                rectangle=(container.x, container.y, container.width, container.height), width=1
            )
        container.bind(
            pos=lambda w, v: (
                setattr(w._bg, "pos", v),
                setattr(w._border, "rectangle", (w.x, w.y, w.width, w.height)),
            ),
            size=lambda w, v: (
                setattr(w._bg, "size", v),
                setattr(w._border, "rectangle", (w.x, w.y, w.width, w.height)),
            ),
        )

        title_bar = BoxLayout(size_hint_y=None, height=dp(24), padding=(dp(6), 0))
        with title_bar.canvas.before:
            Color(0.87, 0.90, 0.93, 1)
            title_bar._bg = Rectangle(pos=title_bar.pos, size=title_bar.size)
        title_bar.bind(
            pos=lambda w, v: setattr(w._bg, "pos", v),
            size=lambda w, v: setattr(w._bg, "size", v),
        )
        t_lbl = Label(
            text="Variables",
            bold=True,
            font_size="11sp",
            halign="left",
            valign="middle",
            color=(0.08, 0.18, 0.30, 1),
        )
        t_lbl.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0], None)))
        title_bar.add_widget(t_lbl)
        container.add_widget(title_bar)

        col_hdr = BoxLayout(size_hint_y=None, height=dp(22), spacing=dp(1))
        name_hdr = DesktopButton(
            text="Name",
            size_hint_x=0.44,
            font_size="11sp",
            bold=True,
            halign="left",
            bg=(0.92, 0.94, 0.96, 1),
            color=(0.12, 0.16, 0.22, 1),
        )
        name_hdr.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0] - dp(6), None)))

        label_hdr = DesktopButton(
            text="Label",
            size_hint_x=0.56,
            font_size="11sp",
            bold=True,
            halign="left",
            bg=(0.92, 0.94, 0.96, 1),
            color=(0.12, 0.16, 0.22, 1),
        )
        label_hdr.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0] - dp(6), None)))

        col_hdr.add_widget(name_hdr)
        col_hdr.add_widget(label_hdr)
        container.add_widget(col_hdr)

        scroll = ScrollView(do_scroll_x=True, do_scroll_y=True, bar_width=dp(4))
        self.variables_list_box = BoxLayout(
            orientation="vertical", size_hint_y=None, spacing=dp(1), padding=dp(1)
        )
        self.variables_list_box.bind(minimum_height=self.variables_list_box.setter("height"))
        scroll.add_widget(self.variables_list_box)
        container.add_widget(scroll)
        return container

    def _set_variable_label(self, var_name, label_text):
        if self.data is None:
            return
        labels = dict(self.data.attrs.get("variable_labels") or {})
        labels[var_name] = label_text
        self.data.attrs["variable_labels"] = labels

    def _get_variable_label(self, var_name):
        if self.data is None:
            return ""
        labels = self.data.attrs.get("variable_labels") or {}
        if isinstance(labels, dict) and labels.get(var_name):
            return str(labels[var_name])
        if var_name == "yhat" or var_name.startswith("yhat"):
            return "Linear prediction"
        if var_name in ("resid", "ehat") or var_name.startswith(("resid", "ehat")):
            return "Residuals"
        return ""

    def _on_variable_tap(self, var_name):
        """Single tap updates Properties; double tap inserts variable name into Command."""
        now = time.monotonic()
        is_double_tap = (
            self._last_var_tap["name"] == var_name
            and (now - self._last_var_tap["time"]) <= 0.45
        )
        self._last_var_tap = {"name": var_name, "time": now}

        self.selected_variable = var_name
        self.refresh_dataset_panels()

        if is_double_tap:
            current = self.command_input.text
            sep = "" if (not current or current.endswith(" ")) else " "
            self.command_input.text = f"{current}{sep}{var_name}"
            self.command_input.focus = True
            self.command_input.cursor = (len(self.command_input.text), 0)
            self._last_var_tap = {"name": None, "time": 0.0}

    def refresh_dataset_panels(self):
        self.render_review()

        if not hasattr(self, "variables_list_box"):
            return

        self.variables_list_box.clear_widgets()

        if self.data is None or len(self.data.columns) == 0:
            self.selected_variable = None
            self.variables_list_box.add_widget(
                Label(
                    text="No dataset loaded.",
                    size_hint_y=None,
                    height=dp(28),
                    font_size="11sp",
                    color=(0.35, 0.40, 0.45, 1),
                )
            )
            self.properties_text.text = (
                "Variables\n"
                "  Name:  —\n"
                "  Label: —\n"
                "  Type:  —\n\n"
                "Data\n"
                "  Observations: 0\n"
                "  Variables:    0"
            )
            self.status_right.text = "OFFLINE  |  Vars: 0  |  Obs: 0"
            return

        if self.selected_variable not in self.data.columns:
            self.selected_variable = str(self.data.columns[0])

        for col in self.data.columns:
            var_name = str(col)
            var_label = self._get_variable_label(var_name)
            is_selected = var_name == self.selected_variable
            row_bg = (0.76, 0.87, 0.99, 1) if is_selected else (1, 1, 1, 1)

            row_box = BoxLayout(size_hint_y=None, height=dp(26), spacing=dp(1))

            name_btn = DesktopButton(
                text=var_name,
                size_hint_x=0.44,
                font_size="11sp",
                bold=is_selected,
                halign="left",
                valign="middle",
                bg=row_bg,
                border_color=(0.88, 0.90, 0.92, 1),
                color=(0.06, 0.10, 0.16, 1),
            )
            name_btn.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0] - dp(6), None)))
            name_btn.bind(on_release=lambda _b, v=var_name: self._on_variable_tap(v))

            lbl_btn = DesktopButton(
                text=var_label,
                size_hint_x=0.56,
                font_size="11sp",
                halign="left",
                valign="middle",
                bg=row_bg,
                border_color=(0.88, 0.90, 0.92, 1),
                color=(0.25, 0.30, 0.35, 1),
            )
            lbl_btn.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0] - dp(6), None)))
            lbl_btn.bind(on_release=lambda _b, v=var_name: self._on_variable_tap(v))

            row_box.add_widget(name_btn)
            row_box.add_widget(lbl_btn)
            self.variables_list_box.add_widget(row_box)

        s = self.data[self.selected_variable]
        s_label = self._get_variable_label(self.selected_variable)
        dtype_str = str(s.dtype)
        disp_fmt = "%9.0g" if pd.api.types.is_numeric_dtype(s) else "%str"
        n_valid = int(s.notna().sum())
        n_miss = int(s.isna().sum())

        var_lines = [
            "Variables",
            f"  Name:        {self.selected_variable}",
            f"  Label:       {s_label}",
            f"  Type:        {dtype_str}",
            f"  Format:      {disp_fmt}",
            f"  Value label: ",
            f"  Valid / Mis: {n_valid:,} / {n_miss:,}",
        ]
        if pd.api.types.is_numeric_dtype(s):
            num = pd.to_numeric(s, errors="coerce").dropna()
            if len(num):
                var_lines.append(f"  Range:       [{num.min():.4g}, {num.max():.4g}]")
                var_lines.append(f"  Mean:        {num.mean():.4g}")

        n = len(self.data)
        k = len(self.data.columns)
        mem_bytes = int(self.data.memory_usage(deep=True).sum())

        data_lines = [
            "",
            "Data",
            f"  Observations: {n:,}",
            f"  Variables:    {k:,}",
            f"  Size:         {mem_bytes:,} bytes",
            f"  File:         {self.dataset_name}",
        ]

        self.properties_text.text = "\n".join(var_lines + data_lines)
        self.dataset_label.text = f"{self.dataset_name} | N={n:,} | K={k:,}"
        self.status_right.text = f"OFFLINE  |  Vars: {k:,}  |  Obs: {n:,}"

    # =========================================================================
    # PANEL BUILDER, OUTPUT & WORKSPACE TABS
    # =========================================================================

    def _make_panel(self, title, initial, return_content=False, markup=False):
        card = BoxLayout(orientation="vertical", padding=dp(2), spacing=dp(1))
        with card.canvas.before:
            Color(0.98, 0.99, 1.0, 1)
            card._panel_bg = Rectangle(pos=card.pos, size=card.size)
            Color(0.72, 0.76, 0.80, 1)
            card._panel_border = Line(
                rectangle=(card.x, card.y, card.width, card.height), width=1
            )

        card.bind(
            pos=lambda inst, val: (
                setattr(inst._panel_bg, "pos", val),
                setattr(inst._panel_border, "rectangle", (inst.x, inst.y, inst.width, inst.height)),
            ),
            size=lambda inst, val: (
                setattr(inst._panel_bg, "size", val),
                setattr(inst._panel_border, "rectangle", (inst.x, inst.y, inst.width, inst.height)),
            ),
        )

        title_bar = BoxLayout(size_hint_y=None, height=dp(24), padding=(dp(6), 0))
        with title_bar.canvas.before:
            Color(0.87, 0.90, 0.93, 1)
            title_bar._bg = Rectangle(pos=title_bar.pos, size=title_bar.size)
        title_bar.bind(
            pos=lambda inst, val: setattr(inst._bg, "pos", val),
            size=lambda inst, val: setattr(inst._bg, "size", val),
        )

        title_lbl = Label(
            text=title,
            bold=True,
            halign="left",
            valign="middle",
            color=(0.08, 0.18, 0.30, 1),
            font_size="11sp",
        )
        title_lbl.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0], None)))
        title_bar.add_widget(title_lbl)
        card.add_widget(title_bar)

        scroll = ScrollView(do_scroll_x=True, do_scroll_y=True, bar_width=dp(4))

        if return_content:
            entries = BoxLayout(
                orientation="vertical", size_hint_y=None, spacing=dp(2), padding=dp(3)
            )
            entries.bind(minimum_height=entries.setter("height"))
            scroll.add_widget(entries)
            card.add_widget(scroll)
            return card, entries

        label = Label(
            text=initial,
            markup=markup,
            size_hint=(None, None),
            halign="left",
            valign="top",
            font_size="11sp",
            font_name="DroidSansMono",
            color=(0.08, 0.10, 0.13, 1),
        )
        label.bind(
            texture_size=lambda inst, size: setattr(
                inst,
                "size",
                (max(scroll.width, size[0] + dp(16)), size[1] + dp(14)),
            )
        )
        scroll.add_widget(label)
        card.add_widget(scroll)
        return card, label

    def set_output(self, title, text, is_error=False):
        safe_title = xml_escape(str(title))
        safe_body = xml_escape(str(text))

        if is_error:
            formatted = (
                f"[b][color=#1b4f8c]. {safe_title}[/color][/b]\n"
                f"[b][color=#b81d24]r(198); {safe_body}[/color][/b]"
            )
        else:
            formatted = (
                f"[b][color=#1b4f8c]. {safe_title}[/color][/b]\n"
                f"{safe_body}"
            )

        self.result_blocks.append(formatted)
        if len(self.result_blocks) > 200:
            self.result_blocks = self.result_blocks[-200:]

        divider = "\n[color=#aeb6bf]" + ("─" * 72) + "[/color]\n"
        self.panel_text.text = divider.join(self.result_blocks)
        if hasattr(self, "results_scroll"):
            self.results_scroll.scroll_y = 0
        self.refresh_dataset_panels()

    def switch_workspace_tab(self, name):
        views = {
            "Results": self.results_view,
            "Data Editor": self.data_editor_view,
            "Do-file Editor": self.do_editor_view,
        }
        if name not in views:
            return

        self.center_content.clear_widgets()
        self.center_content.add_widget(views[name])
        self.active_workspace_tab = name

        for tab_name, button in self.workspace_tab_buttons.items():
            if tab_name == name:
                button.background_color = (0.16, 0.42, 0.72, 1)
                button.color = (1, 1, 1, 1)
            else:
                button.background_color = (0.86, 0.89, 0.92, 1)
                button.color = (0.10, 0.14, 0.18, 1)

    def show_tab(self, name):
        if name == "Results":
            self.switch_workspace_tab("Results")
            self.workspace_scroll.scroll_x = 0.45
        elif name == "Data Editor":
            self.show_data_editor()
        elif name == "Do-file Editor":
            self.open_do_file_editor()
        elif name == "Review":
            self.render_review()
            self.workspace_scroll.scroll_x = 0
        elif name in ("Variables", "Properties"):
            self.refresh_dataset_panels()
            self.workspace_scroll.scroll_x = 1
        elif name == "Command":
            self.command_input.focus = True

    def render_review(self):
        self.review_content.clear_widgets()
        if not self.history:
            self.review_content.add_widget(
                Label(
                    text="No commands yet.",
                    size_hint_y=None,
                    height=dp(30),
                    font_size="11sp",
                    color=(0.35, 0.40, 0.45, 1),
                )
            )
            return

        for index, entry in enumerate(self.history):
            command = entry[2:] if entry.startswith(". ") else entry
            btn = DesktopButton(
                text=f"{index + 1:>3}. {command}",
                size_hint_y=None,
                height=dp(28),
                font_size="11sp",
                halign="left",
                valign="middle",
                bg=(0.96, 0.97, 0.98, 1),
                border_color=(0.88, 0.90, 0.92, 1),
                color=(0.10, 0.14, 0.18, 1),
            )
            btn.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0] - dp(10), None)))
            btn.bind(
                on_release=lambda _inst, c=command, i=index: self.retrieve_command(c, i)
            )
            self.review_content.add_widget(btn)

    # =========================================================================
    # DATA EDITOR & DO-FILE EDITOR
    # =========================================================================

    def show_data_editor(self, *_):
        if not self.require_data():
            return

        page_size = 30
        state = {"page": 0, "selected": None, "mode": "Browse"}

        outer = BoxLayout(orientation="vertical", padding=dp(4), spacing=dp(4))
        with outer.canvas.before:
            Color(0.96, 0.97, 0.98, 1)
            outer._bg = Rectangle(pos=outer.pos, size=outer.size)
        outer.bind(
            pos=lambda w, v: setattr(w._bg, "pos", v),
            size=lambda w, v: setattr(w._bg, "size", v),
        )

        top_bar = BoxLayout(size_hint_y=None, height=dp(34), spacing=dp(4))
        browse_btn = DesktopButton(text="Browse", size_hint_x=None, width=dp(90))
        edit_mode_btn = DesktopButton(text="Edit", size_hint_x=None, width=dp(75))

        self.inline_cell_input = TextInput(
            hint_text="Select cell in Edit mode...",
            multiline=False,
            font_size="12sp",
            disabled=True,
        )
        apply_inline_btn = DesktopButton(
            text="Set",
            size_hint_x=None,
            width=dp(60),
            disabled=True,
            bg=(0.16, 0.42, 0.72, 1),
            color=(1, 1, 1, 1),
        )
        close_btn = DesktopButton(text="Close", size_hint_x=None, width=dp(64))
        close_btn.bind(on_release=lambda *_: self.switch_workspace_tab("Results"))

        top_bar.add_widget(browse_btn)
        top_bar.add_widget(edit_mode_btn)
        top_bar.add_widget(self.inline_cell_input)
        top_bar.add_widget(apply_inline_btn)
        top_bar.add_widget(close_btn)
        outer.add_widget(top_bar)

        page_label = Label(
            text="",
            size_hint_y=None,
            height=dp(22),
            font_size="11sp",
            halign="left",
            color=(0.15, 0.22, 0.30, 1),
        )
        page_label.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0], None)))
        outer.add_widget(page_label)

        row_width = dp(54)
        col_width = dp(125)

        table_scroll = ScrollView(do_scroll_x=True, do_scroll_y=True, bar_width=dp(5))
        table = GridLayout(
            cols=len(self.data.columns) + 1,
            size_hint=(None, None),
            spacing=dp(1),
        )
        table.width = row_width + col_width * len(self.data.columns)
        table.bind(minimum_height=table.setter("height"))
        table_scroll.add_widget(table)
        outer.add_widget(table_scroll)

        nav = BoxLayout(size_hint_y=None, height=dp(34), spacing=dp(4))
        prev_btn = DesktopButton(text="◀ Previous Page")
        next_btn = DesktopButton(text="Next Page ▶")
        nav.add_widget(prev_btn)
        nav.add_widget(next_btn)
        outer.add_widget(nav)

        def display_value(value):
            if pd.isna(value):
                return "."
            if isinstance(value, (float, np.floating)):
                return f"{value:.6g}"
            return str(value)

        def commit_inline_edit(*_):
            if state["mode"] != "Edit" or state["selected"] is None:
                return
            row_pos, variable = state["selected"]
            raw_value = self.inline_cell_input.text.strip()
            try:
                old = self.data.iloc[row_pos][variable]
                if raw_value.lower() in ("", ".", "nan", "na", "missing"):
                    val = np.nan
                elif pd.api.types.is_numeric_dtype(self.data[variable]):
                    val = float(raw_value)
                    if pd.api.types.is_integer_dtype(self.data[variable]) and val.is_integer():
                        val = int(val)
                else:
                    val = raw_value

                self.data.iat[row_pos, self.data.columns.get_loc(variable)] = val
                render_page()
                self.refresh_dataset_panels()
                self.set_output(
                    f"replace {variable} = {raw_value} in {row_pos + 1}",
                    f"(1 real change made: {old} -> {val})",
                )
            except Exception as exc:
                self.set_output("Data Editor error", str(exc), is_error=True)

        self.inline_cell_input.bind(on_text_validate=commit_inline_edit)
        apply_inline_btn.bind(on_release=commit_inline_edit)

        def update_controls():
            is_edit = state["mode"] == "Edit"
            browse_btn.background_color = (
                (0.86, 0.89, 0.92, 1) if is_edit else (0.16, 0.42, 0.72, 1)
            )
            browse_btn.color = (0.1, 0.14, 0.18, 1) if is_edit else (1, 1, 1, 1)
            edit_mode_btn.background_color = (
                (0.16, 0.42, 0.72, 1) if is_edit else (0.86, 0.89, 0.92, 1)
            )
            edit_mode_btn.color = (1, 1, 1, 1) if is_edit else (0.1, 0.14, 0.18, 1)
            has_sel = is_edit and state["selected"] is not None
            self.inline_cell_input.disabled = not has_sel
            apply_inline_btn.disabled = not has_sel

        def render_page(*_):
            table.clear_widgets()
            total = len(self.data)
            pages = max(1, (total + page_size - 1) // page_size)
            state["page"] = max(0, min(state["page"], pages - 1))
            first = state["page"] * page_size
            last = min(first + page_size, total)

            page_label.text = (
                f"Obs {first + 1 if total else 0}–{last} of {total:,}  |  "
                f"Page {state['page'] + 1}/{pages}  |  Vars: {len(self.data.columns)}"
            )

            table.add_widget(
                DesktopButton(
                    text="Obs",
                    size_hint=(None, None),
                    size=(row_width, dp(32)),
                    font_size="11sp",
                    bold=True,
                    bg=(0.78, 0.83, 0.89, 1),
                    color=(0.08, 0.14, 0.22, 1),
                )
            )
            for col in self.data.columns:
                table.add_widget(
                    DesktopButton(
                        text=str(col),
                        size_hint=(None, None),
                        size=(col_width, dp(32)),
                        font_size="11sp",
                        bold=True,
                        bg=(0.83, 0.88, 0.93, 1),
                        color=(0.08, 0.14, 0.22, 1),
                    )
                )

            for row_pos in range(first, last):
                table.add_widget(
                    DesktopButton(
                        text=str(row_pos + 1),
                        size_hint=(None, None),
                        size=(row_width, dp(30)),
                        font_size="10sp",
                        bg=(0.90, 0.92, 0.94, 1),
                        color=(0.20, 0.25, 0.30, 1),
                    )
                )
                for col in self.data.columns:
                    selected = state["selected"] == (row_pos, col)
                    val = self.data.iloc[row_pos][col]
                    is_num = pd.api.types.is_numeric_dtype(self.data[col])
                    cell = DesktopButton(
                        text=display_value(val),
                        size_hint=(None, None),
                        size=(col_width, dp(30)),
                        font_size="11sp",
                        font_name="DroidSansMono",
                        halign="right" if is_num else "left",
                        valign="middle",
                        color=(0.65, 0.12, 0.12, 1) if not is_num else (0.06, 0.08, 0.12, 1),
                        bg=(
                            (0.76, 0.87, 0.99, 1)
                            if selected
                            else ((1, 1, 1, 1) if row_pos % 2 == 0 else (0.96, 0.97, 0.99, 1))
                        ),
                        border_color=(0.86, 0.88, 0.91, 1),
                    )
                    cell.bind(
                        size=lambda inst, v: setattr(inst, "text_size", (v[0] - dp(10), v[1]))
                    )
                    cell.bind(on_release=lambda _b, r=row_pos, c=col: select_cell(r, c))
                    table.add_widget(cell)

            prev_btn.disabled = state["page"] == 0
            next_btn.disabled = state["page"] >= pages - 1
            update_controls()

        def select_cell(row_pos, variable):
            state["selected"] = (row_pos, variable)
            if state["mode"] == "Edit":
                self.inline_cell_input.text = display_value(self.data.iloc[row_pos][variable])
                self.inline_cell_input.focus = True
            render_page()

        browse_btn.bind(on_release=lambda *_: (state.update(mode="Browse"), update_controls()))
        edit_mode_btn.bind(
            on_release=lambda *_: (
                state.update(mode="Edit"),
                update_controls(),
                select_cell(*state["selected"]) if state["selected"] else None,
            )
        )
        prev_btn.bind(
            on_release=lambda *_: (state.update(page=state["page"] - 1, selected=None), render_page())
        )
        next_btn.bind(
            on_release=lambda *_: (state.update(page=state["page"] + 1, selected=None), render_page())
        )

        render_page()
        self.data_editor_view.clear_widgets()
        self.data_editor_view.add_widget(outer)
        self.switch_workspace_tab("Data Editor")

    def open_do_file_editor(self, *_):
        if hasattr(self, "do_editor_input"):
            self.switch_workspace_tab("Do-file Editor")
            return

        box = BoxLayout(orientation="vertical", padding=dp(5), spacing=dp(4))
        path_label = Label(
            text=self.do_file_path or "Untitled.do",
            size_hint_y=None,
            height=dp(22),
            font_size="11sp",
            halign="left",
            color=(0.12, 0.22, 0.34, 1),
        )
        path_label.bind(size=lambda inst, val: setattr(inst, "text_size", (val[0], None)))

        editor = TextInput(
            text="* Do-file script\n",
            multiline=True,
            font_size="13sp",
            font_name="DroidSansMono",
            size_hint=(1, 1),
            background_color=(1, 1, 1, 1),
            foreground_color=(0.08, 0.08, 0.08, 1),
        )
        self.do_editor_input = editor
        self.do_editor_path_label = path_label

        actions = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(4))
        for label, cb in [
            ("New", self.new_do_file),
            ("Open", self.open_do_file),
            ("Save", self.save_do_file),
            ("Save As", self.save_do_file_as),
            ("Do / Run", self.run_do_file),
            ("Close", lambda *_: self.switch_workspace_tab("Results")),
        ]:
            btn = DesktopButton(text=label, font_size="11sp")
            btn.bind(on_release=cb)
            actions.add_widget(btn)

        box.add_widget(path_label)
        box.add_widget(editor)
        box.add_widget(actions)

        self.do_editor_view.clear_widgets()
        self.do_editor_view.add_widget(box)
        self.switch_workspace_tab("Do-file Editor")

    def new_do_file(self, *_):
        if not hasattr(self, "do_editor_input"):
            self.open_do_file_editor()
        self.do_editor_input.text = ""
        self.do_file_path = ""
        self.do_editor_path_label.text = "Untitled.do"

    def open_do_file(self, *_):
        chooser = FileChooserListView(path=DATA_FOLDER, filters=["*.do", "*.txt"])
        box = BoxLayout(orientation="vertical", padding=dp(6), spacing=dp(5))
        box.add_widget(chooser)
        row = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(5))
        pop = Popup(title="Open Do-file", content=box, size_hint=(0.9, 0.85))
        ok = Button(text="Open")
        cancel = Button(text="Cancel")
        row.add_widget(ok)
        row.add_widget(cancel)
        box.add_widget(row)

        def load(*_):
            if not chooser.selection:
                return
            try:
                path = chooser.selection[0]
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                pop.dismiss()
                self.open_do_file_editor()
                self.do_editor_input.text = content
                self.do_file_path = path
                self.do_editor_path_label.text = path
                self.set_output(f'do "{path}"', "Do-file loaded into editor.")
            except Exception as exc:
                self.set_output("Do-file open error", str(exc), is_error=True)

        ok.bind(on_release=load)
        cancel.bind(on_release=pop.dismiss)
        pop.open()

    def save_do_file(self, *_):
        if not hasattr(self, "do_editor_input"):
            self.open_do_file_editor()
            return
        if self.do_file_path:
            self._write_do_file(self.do_file_path)
        else:
            self.save_do_file_as()

    def save_do_file_as(self, *_):
        if not hasattr(self, "do_editor_input"):
            self.open_do_file_editor()
            return
        box = BoxLayout(orientation="vertical", padding=dp(8), spacing=dp(6))
        field = TextInput(
            text=os.path.basename(self.do_file_path) or "analysis.do",
            multiline=False,
            size_hint_y=None,
            height=dp(40),
        )
        box.add_widget(Label(text="Filename (.do):", size_hint_y=None, height=dp(26)))
        box.add_widget(field)
        row = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(5))
        pop = Popup(title="Save Do-file As", content=box, size_hint=(0.85, 0.34))
        save = Button(text="Save")
        cancel = Button(text="Cancel")
        row.add_widget(save)
        row.add_widget(cancel)
        box.add_widget(row)

        def choose(*_):
            fn = field.text.strip()
            if not fn:
                return
            if not fn.lower().endswith(".do"):
                fn += ".do"
            path = os.path.join(DATA_FOLDER, os.path.basename(fn))
            if self._write_do_file(path):
                pop.dismiss()

        save.bind(on_release=choose)
        cancel.bind(on_release=pop.dismiss)
        pop.open()

    def _write_do_file(self, path):
        try:
            os.makedirs(os.path.dirname(path) or DATA_FOLDER, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.do_editor_input.text)
            self.do_file_path = path
            self.do_editor_path_label.text = path
            self.set_output("save do-file", f"file {path} saved")
            return True
        except Exception as exc:
            self.set_output("Do-file save error", str(exc), is_error=True)
            return False

    def run_do_file(self, *_):
        if not hasattr(self, "do_editor_input"):
            self.open_do_file_editor()
            return
        source = self.do_editor_input.text
        if not source.strip():
            self.set_output("do", "Do-file editor is empty.")
            return

        self.switch_workspace_tab("Results")
        commands = []
        pending = ""
        for line in source.splitlines():
            part = line.strip()
            if not part or part.startswith(("*", "//", "/*", "*/")):
                continue
            if part.endswith("///"):
                pending += part[:-3].rstrip() + " "
                continue
            commands.append((pending + part).strip())
            pending = ""
        if pending.strip():
            commands.append(pending.strip())

        for cmd in commands:
            self.execute_command(cmd)

    # =========================================================================
    # DIALOGS & FILE I/O
    # =========================================================================

    def shortcuts_dialog(self, *_):
        msg = (
            "Ctrl+O          Open dataset (.dta / .csv)\n"
            "Ctrl+S          Save dataset\n"
            "Ctrl+9          Open Do-file Editor\n"
            "Ctrl+R          Run Do-file\n"
            "PageUp/PageDn   Scroll command history\n"
            "F1              Help"
        )
        Popup(title="Keyboard Shortcuts", content=Label(text=msg), size_hint=(0.75, 0.45)).open()

    def about_dialog(self, *_):
        Popup(
            title="About Dani stata",
            content=Label(
                text="Dani stata/MP 24.0 — Offline Statistical & Econometric App",
                halign="center",
            ),
            size_hint=(0.8, 0.28),
        ).open()

    def copy_command(self, *_):
        from kivy.core.clipboard import Clipboard

        Clipboard.copy(self.command_input.text)
        self.set_output("clipboard", "Command copied to clipboard.")

    def tabulate_dialog(self, *_):
        self.variable_command_dialog("Tabulate", "tabulate")

    def correlate_dialog(self, *_):
        self.variable_command_dialog("Correlate", "correlate")

    def variable_command_dialog(self, title, command):
        if not self.require_data():
            return
        box = BoxLayout(orientation="vertical", padding=dp(8), spacing=dp(6))
        box.add_widget(Label(text="Enter variable name(s):", size_hint_y=None, height=dp(26)))
        field = TextInput(multiline=False, hint_text="e.g. y x1 x2", size_hint_y=None, height=dp(40))
        box.add_widget(field)
        row = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(5))
        pop = Popup(title=title, content=box, size_hint=(0.85, 0.35))
        run = Button(text="Run")
        cancel = Button(text="Cancel")
        row.add_widget(run)
        row.add_widget(cancel)
        box.add_widget(row)

        run.bind(
            on_release=lambda *_: (
                pop.dismiss(),
                self.execute_command(f"{command} {field.text.strip()}") if field.text.strip() else None,
            )
        )
        cancel.bind(on_release=pop.dismiss)
        pop.open()

    def regression_dialog(self, *_):
        if not self.require_data():
            return
        box = BoxLayout(orientation="vertical", padding=dp(8), spacing=dp(6))
        y = TextInput(hint_text="Dependent variable (Y)", multiline=False, size_hint_y=None, height=dp(40))
        x = TextInput(hint_text="Independent variables (X1 X2 ...)", multiline=False, size_hint_y=None, height=dp(40))
        box.add_widget(Label(text="Dependent variable:", size_hint_y=None, height=dp(24)))
        box.add_widget(y)
        box.add_widget(Label(text="Independent variables:", size_hint_y=None, height=dp(24)))
        box.add_widget(x)
        row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(5))
        pop = Popup(title="Linear Regression (OLS)", content=box, size_hint=(0.88, 0.5))
        go = Button(text="Run")
        cancel = Button(text="Cancel")
        row.add_widget(go)
        row.add_widget(cancel)
        box.add_widget(row)

        def run(*_):
            cmd = f"regress {y.text.strip()} {x.text.strip().replace(',', ' ')}"
            pop.dismiss()
            self.execute_command(cmd)

        go.bind(on_release=run)
        cancel.bind(on_release=pop.dismiss)
        pop.open()

    def predict_dialog(self, *_):
        """Postestimation prediction dialog: yhat, residuals, stdp, stdf."""
        if not self.require_data():
            return
        if self.model is None:
            self.set_output("predict", "last estimates not found; run regress first", is_error=True)
            return

        box = BoxLayout(orientation="vertical", padding=dp(8), spacing=dp(6))
        name_in = TextInput(text="yhat", multiline=False, size_hint_y=None, height=dp(40))
        opt_in = TextInput(
            text="xb",
            hint_text="xb | residuals | stdp | stdf",
            multiline=False,
            size_hint_y=None,
            height=dp(40),
        )
        box.add_widget(Label(text="New variable name:", size_hint_y=None, height=dp(24)))
        box.add_widget(name_in)
        box.add_widget(Label(text="Statistic (xb, residuals, stdp, stdf):", size_hint_y=None, height=dp(24)))
        box.add_widget(opt_in)

        row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(5))
        pop = Popup(title="Postestimation: Predict", content=box, size_hint=(0.88, 0.5))
        go = Button(text="Create")
        cancel = Button(text="Cancel")
        row.add_widget(go)
        row.add_widget(cancel)
        box.add_widget(row)

        def run(*_):
            vname = name_in.text.strip() or "yhat"
            opt = opt_in.text.strip() or "xb"
            pop.dismiss()
            self.execute_command(f"predict {vname}, {opt}")

        go.bind(on_release=run)
        cancel.bind(on_release=pop.dismiss)
        pop.open()

    def twoway_dialog(self, *_):
        """Stata-style twoway builder dialog."""
        if not self.require_data():
            return
        numeric = [str(c) for c in self.data.select_dtypes(include=[np.number]).columns]
        default_y = numeric[0] if numeric else ""
        default_x = numeric[1] if len(numeric) > 1 else ""

        box = BoxLayout(orientation="vertical", padding=dp(8), spacing=dp(6))
        expr_in = TextInput(
            text=f"(scatter {default_y} {default_x})" if default_y and default_x else "(scatter y x)",
            hint_text="e.g. (scatter y x) (line yhat x)",
            multiline=False,
            size_hint_y=None,
            height=dp(40),
        )
        title_in = TextInput(
            text="",
            hint_text="Optional graph title",
            multiline=False,
            size_hint_y=None,
            height=dp(40),
        )
        box.add_widget(Label(text="Twoway plot expressions:", size_hint_y=None, height=dp(24)))
        box.add_widget(expr_in)
        box.add_widget(Label(text="Title (optional):", size_hint_y=None, height=dp(24)))
        box.add_widget(title_in)

        row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(5))
        pop = Popup(title="Twoway Graph", content=box, size_hint=(0.9, 0.48))
        go = Button(text="Plot")
        cancel = Button(text="Cancel")
        row.add_widget(go)
        row.add_widget(cancel)
        box.add_widget(row)

        def run(*_):
            body = expr_in.text.strip()
            t = title_in.text.strip()
            cmd = f"twoway {body}" + (f', title("{t}")' if t else "")
            pop.dismiss()
            self.execute_command(cmd)

        go.bind(on_release=run)
        cancel.bind(on_release=pop.dismiss)
        pop.open()

    def graph_dialog(self, kind):
        if not self.require_data():
            return
        numeric = [str(c) for c in self.data.select_dtypes(include=[np.number]).columns]
        box = BoxLayout(orientation="vertical", padding=dp(8), spacing=dp(6))
        box.add_widget(Label(text="Variable (Y):", size_hint_y=None, height=dp(24)))
        y = TextInput(text=numeric[0] if numeric else "", multiline=False, size_hint_y=None, height=dp(40))
        box.add_widget(y)

        x = None
        if kind in ("scatter", "line"):
            box.add_widget(Label(text="Variable (X):", size_hint_y=None, height=dp(24)))
            x = TextInput(
                text=numeric[1] if len(numeric) > 1 else "",
                multiline=False,
                size_hint_y=None,
                height=dp(40),
            )
            box.add_widget(x)

        row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(5))
        pop = Popup(title=f"{kind.title()} Graph", content=box, size_hint=(0.85, 0.45))
        run = Button(text="Plot")
        cancel = Button(text="Cancel")
        row.add_widget(run)
        row.add_widget(cancel)
        box.add_widget(row)

        def make(*_):
            cmd = f"{kind} {y.text.strip()}" + (f" {x.text.strip()}" if x else "")
            pop.dismiss()
            self.execute_command(cmd)

        run.bind(on_release=make)
        cancel.bind(on_release=pop.dismiss)
        pop.open()

    def open_dataset(self, *_):
        chooser = FileChooserListView(path=DATA_FOLDER, filters=["*.dta", "*.csv"])
        box = BoxLayout(orientation="vertical", spacing=dp(5), padding=dp(6))
        box.add_widget(chooser)
        row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(5))
        pop = Popup(title="Open Dataset", content=box, size_hint=(0.92, 0.88))
        ok = Button(text="Open")
        cancel = Button(text="Cancel")
        row.add_widget(ok)
        row.add_widget(cancel)
        box.add_widget(row)

        def load(*_):
            if not chooser.selection:
                return
            path = chooser.selection[0]
            try:
                labels = {}
                if path.lower().endswith(".dta"):
                    reader = pd.read_stata(path, iterator=True)
                    try:
                        labels = reader.variable_labels() or {}
                    except Exception:
                        labels = {}
                    df = reader.read()
                else:
                    df = pd.read_csv(path)

                df.attrs["variable_labels"] = labels
                self.data = df
                self.dataset_name = os.path.basename(path)
                self.model = None
                self.model_sample = None
                self.selected_variable = str(df.columns[0]) if len(df.columns) else None
                pop.dismiss()
                self.set_output(
                    f'use "{path}", clear',
                    f"Loaded {self.dataset_name} ({len(df):,} obs, {len(df.columns):,} vars)",
                )
            except Exception as e:
                self.set_output("use error", str(e), is_error=True)

        ok.bind(on_release=load)
        cancel.bind(on_release=pop.dismiss)
        pop.open()

    def save_dataset(self, *_):
        if not self.require_data():
            return
        content = BoxLayout(orientation="vertical", padding=dp(8), spacing=dp(6))
        name = TextInput(text="mydata.dta", multiline=False, size_hint_y=None, height=dp(40))
        content.add_widget(Label(text="Save filename (.dta or .csv):", size_hint_y=None, height=dp(26)))
        content.add_widget(name)
        row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(5))
        pop = Popup(title="Save Dataset", content=content, size_hint=(0.85, 0.34))
        save = Button(text="Save")
        cancel = Button(text="Cancel")
        row.add_widget(save)
        row.add_widget(cancel)
        content.add_widget(row)

        def do_save(*_):
            fn = name.text.strip()
            if not fn.lower().endswith((".dta", ".csv")):
                fn += ".dta"
            path = os.path.join(DATA_FOLDER, os.path.basename(fn))
            try:
                if path.lower().endswith(".dta"):
                    var_labels = self.data.attrs.get("variable_labels") or {}
                    valid_labels = {k: v for k, v in var_labels.items() if k in self.data.columns}
                    self.data.to_stata(
                        path,
                        write_index=False,
                        variable_labels=valid_labels if valid_labels else None,
                    )
                else:
                    self.data.to_csv(path, index=False)
                pop.dismiss()
                self.set_output(f'save "{path}", replace', f"file {path} saved")
            except Exception as e:
                self.set_output("save error", str(e), is_error=True)

        save.bind(on_release=do_save)
        cancel.bind(on_release=pop.dismiss)
        pop.open()

    # =========================================================================
    # HISTORY & KEYBOARD NAVIGATION
    # =========================================================================

    def retrieve_command(self, command, index=None):
        self.command_input.text = command
        self.command_input.focus = True
        if index is not None:
            self.history_index = index
        self.update_history_buttons()

    def previous_command(self, *_):
        if not self.history:
            return
        if self.history_index >= len(self.history):
            self.history_index = len(self.history) - 1
        elif self.history_index > 0:
            self.history_index -= 1
        entry = self.history[self.history_index]
        self.retrieve_command(entry[2:] if entry.startswith(". ") else entry, self.history_index)

    def next_command(self, *_):
        if not self.history:
            return
        if self.history_index < len(self.history) - 1:
            self.history_index += 1
            entry = self.history[self.history_index]
            self.retrieve_command(entry[2:] if entry.startswith(". ") else entry, self.history_index)
        else:
            self.history_index = len(self.history)
            self.command_input.text = ""
            self.update_history_buttons()

    def update_history_buttons(self):
        if hasattr(self, "prev_command_btn"):
            self.prev_command_btn.disabled = not self.history
            self.next_command_btn.disabled = not self.history

    def on_key_down(self, _window, key, _scancode, codepoint, modifiers):
        mods = [str(m).lower() for m in (modifiers or [])]
        ctrl = "ctrl" in mods or "control" in mods

        if key == 280:
            self.previous_command()
            return True
        if key == 281:
            self.next_command()
            return True
        if ctrl and codepoint and codepoint.lower() == "o":
            self.open_dataset()
            return True
        if ctrl and codepoint and codepoint.lower() == "s":
            self.save_dataset()
            return True
        if ctrl and codepoint and codepoint.lower() == "r":
            self.run_do_file()
            return True
        if ctrl and (codepoint == "9" or key == 57):
            self.open_do_file_editor()
            return True
        if key == 282:
            self.execute_command("help")
            return True
        return False

    # =========================================================================
    # COMMAND PARSER & STATISTICAL ENGINE
    # =========================================================================

    def require_data(self):
        if self.data is None:
            self.set_output(
                "Dani stata", "no dataset in memory; open a .dta or .csv file first", is_error=True
            )
            return False
        return True

    def require_model(self):
        if self.model is None:
            raise ValueError("last estimates not found; run regress first")

    def check_vars(self, cols):
        missing = [c for c in cols if c not in self.data.columns]
        if missing:
            raise ValueError(f"variable(s) not found: {', '.join(missing)}")

    def _translate_stata_expr(self, expr):
        expr = re.sub(
            r"\binrange\(\s*([A-Za-z_][\w]*)\s*,\s*([^,]+),\s*([^\)]+)\)",
            r"(\1 >= \2) & (\1 <= \3)",
            expr,
            flags=re.IGNORECASE,
        )
        expr = re.sub(r"\bmissing\(\s*([A-Za-z_][\w]*)\s*\)", r"\1.isna()", expr, flags=re.IGNORECASE)
        expr = re.sub(r"\band\b", "&", expr, flags=re.IGNORECASE)
        expr = re.sub(r"\bor\b", "|", expr, flags=re.IGNORECASE)
        expr = re.sub(r"\bnot\b", "~", expr, flags=re.IGNORECASE)
        expr = re.sub(r"!(?!=)", "~", expr)
        expr = re.sub(r"(?<![<>=!])=(?!=)", "==", expr)
        return expr

    def _split_command_qualifiers(self, raw):
        matches = []
        quote = None
        depth = 0
        i = 0

        while i < len(raw):
            char = raw[i]
            if quote:
                if char == quote:
                    if i + 1 < len(raw) and raw[i + 1] == quote:
                        i += 2
                        continue
                    quote = None
                elif char == "\\" and i + 1 < len(raw):
                    i += 2
                    continue
            else:
                if char in ("'", '"'):
                    quote = char
                elif char == "(":
                    depth += 1
                elif char == ")":
                    depth = max(0, depth - 1)
                elif depth == 0 and (i == 0 or raw[i - 1].isspace()):
                    match = re.match(r"(if|in)\b", raw[i:], flags=re.IGNORECASE)
                    if match and (
                        i + len(match.group(0)) == len(raw)
                        or raw[i + len(match.group(0))].isspace()
                    ):
                        matches.append((i, i + len(match.group(0)), match.group(1).lower()))
                        i += len(match.group(0))
                        continue
            i += 1

        if not matches:
            return raw.split(), np.arange(len(self.data), dtype=int), False

        first = matches[0][0]
        base = raw[:first].strip()
        qualifiers = {}

        for j, (begin, content_start, name) in enumerate(matches):
            finish = matches[j + 1][0] if j + 1 < len(matches) else len(raw)
            value = raw[content_start:finish].strip()
            if name in qualifiers:
                raise ValueError(f"Only one {name} qualifier is allowed.")
            qualifiers[name] = value

        selected = pd.Series(True, index=self.data.index)

        if "in" in qualifiers:
            spec = qualifiers["in"].strip()
            range_match = re.match(
                r"^(-?\d+|f|first|l|last)?\s*(?:/\s*(-?\d+|f|first|l|last)?)?\s*$",
                spec,
                flags=re.IGNORECASE,
            )
            if not range_match:
                raise ValueError("Use in first/last, in 1/20, or in 5.")
            left, right = range_match.groups()
            n = len(self.data)

            def endpoint(token, default):
                if not token:
                    return default
                token = token.lower()
                if token in ("f", "first"):
                    return 1
                if token in ("l", "last"):
                    return n
                val = int(token)
                return n + val + 1 if val < 0 else val

            if "/" in spec:
                lo, hi = endpoint(left, 1), endpoint(right, n)
            else:
                lo = hi = endpoint(left, 1)

            lo, hi = max(1, lo), min(n, hi)
            pos = np.zeros(n, dtype=bool)
            if hi >= lo:
                pos[lo - 1 : hi] = True
            selected &= pd.Series(pos, index=self.data.index)

        if "if" in qualifiers:
            expr = qualifiers["if"].strip()
            if not expr:
                raise ValueError("An expression is required after if.")
            py_expr = self._translate_stata_expr(expr)
            mask = self.data.eval(py_expr, engine="python")
            if not isinstance(mask, pd.Series):
                mask = pd.Series(bool(mask), index=self.data.index)
            selected &= mask.reindex(self.data.index).fillna(False).astype(bool)

        return base.split(), np.flatnonzero(selected.to_numpy()), True

    def _parse_options_tail(self, raw):
        """Extract trailing `, title("...")` / `, options` from graph/summary commands."""
        title_match = re.search(r'\btitle\(\s*["\']?([^"\')]+)["\']?\s*\)', raw, flags=re.I)
        title = title_match.group(1).strip() if title_match else None
        return {"title": title}

    def run_command(self, *_):
        cmd = self.command_input.text.strip()
        self.command_input.text = ""
        if cmd:
            self.execute_command(cmd)

    def execute_command(self, command):
        self.history.append(". " + command)
        self.history_index = len(self.history)
        self.update_history_buttons()
        self.render_review()

        raw = command.strip()
        parts = raw.split()
        if not parts:
            return

        op = parts[0].lower().rstrip(",")
        original_data = self.data
        temporary_subset = False

        try:
            if op == "help":
                self.set_output(raw, self.help_text())
                return

            if op in ("history", "review"):
                self.show_tab("Review")
                return

            if op in ("cls", "clearresults"):
                self.result_blocks = []
                self.panel_text.text = "[color=#5c6670]Results window cleared.[/color]"
                return

            if op == "clear":
                self.data = None
                self.model = None
                self.model_sample = None
                self.dataset_label.text = "No dataset loaded"
                self.set_output(raw, "Dataset cleared from memory.")
                return

            if op == "open":
                self.open_dataset()
                return

            if not self.require_data():
                return

            parts, selected_rows, qualifier_used = self._split_command_qualifiers(raw)
            op = parts[0].lower().rstrip(",")

            read_only_cmds = {
                "codebook", "code", "tabulate", "tab", "describe", "summarize",
                "sum", "count", "list", "correlate", "corr", "regress", "reg",
                "histogram", "hist", "scatter", "line", "twoway", "avplot", "rvfplot", "assert",
            }

            if qualifier_used and op in read_only_cmds:
                self.data = original_data.iloc[selected_rows].copy()
                self.data.attrs["_mystata_obs_numbers"] = selected_rows + 1
                temporary_subset = True

            # --- COMMAND DISPATCH ---
            if op in ("codebook", "code"):
                cols = [c.rstrip(",") for c in (parts[1:] if len(parts) > 1 else self.data.columns)]
                self.check_vars(cols)
                blocks = []
                for var in cols:
                    s = self.data[var]
                    lbl = self._get_variable_label(var)
                    header = f"{var}  (type: {s.dtype})" + (f'  — "{lbl}"' if lbl else "")
                    blocks.extend([
                        "─" * 65,
                        header,
                        "─" * 65,
                        f"  Obs: {len(s):,}   Valid: {s.notna().sum():,}   "
                        f"Missing: {s.isna().sum():,}   Unique: {s.nunique(dropna=True):,}",
                    ])
                    if pd.api.types.is_numeric_dtype(s):
                        num = pd.to_numeric(s, errors="coerce")
                        if num.notna().any():
                            blocks.append(
                                f"  Mean: {num.mean():.4f}   Std. dev.: {num.std():.4f}   "
                                f"Min: {num.min():.4f}   Max: {num.max():.4f}"
                            )
                out = "\n".join(blocks)

            elif op in ("tabulate", "tab"):
                if len(parts) < 2:
                    raise ValueError("Use: tabulate variable")
                var = parts[1].rstrip(",")
                self.check_vars([var])
                counts = self.data[var].value_counts(dropna=False, sort=True)
                total = len(self.data)
                rows = [
                    f"{var:>12} |      Freq.     Percent        Cum.",
                    "-------------+-----------------------------------",
                ]
                cum = 0.0
                for val, freq in counts.items():
                    lbl = "." if pd.isna(val) else str(val)
                    pct = (freq / total * 100) if total else 0.0
                    cum += pct
                    rows.append(f"{lbl:>12} | {freq:10,d} {pct:10.2f} {cum:11.2f}")
                rows.extend([
                    "-------------+-----------------------------------",
                    f"{'Total':>12} | {total:10,d} {100.0 if total else 0.0:10.2f}",
                ])
                out = "\n".join(rows)

            elif op == "describe":
                cols = [c.rstrip(",") for c in (parts[1:] if len(parts) > 1 else self.data.columns)]
                self.check_vars(cols)
                mem_kb = int(self.data.memory_usage(index=True, deep=True).sum() / 1024)
                lines = [
                    f"Contains data from {self.dataset_name}",
                    f" Observations: {len(self.data):>10,}",
                    f" Variables:    {len(self.data.columns):>10,}",
                    f" Size:         {mem_kb:>10,} KB",
                    "",
                    "Variable name      Storage type   Display format   Variable label",
                    "─" * 70,
                ]
                for var in cols:
                    s = self.data[var]
                    fmt = "%9.0g" if pd.api.types.is_numeric_dtype(s) else "%str"
                    lbl = self._get_variable_label(var)
                    lines.append(f"{var[:18]:<18} {str(s.dtype):<14} {fmt:<16} {lbl}")
                out = "\n".join(lines)

            elif op in ("summarize", "sum"):
                detail = (
                    any(t.strip(",").lower() == "detail" for t in parts[1:])
                    or ", detail" in raw.lower()
                )
                cols = [t.strip(",") for t in parts[1:] if t.strip(",").lower() != "detail"]
                cols = cols or list(self.data.select_dtypes(include="number").columns)
                self.check_vars(cols)
                numeric = self.data[cols].apply(pd.to_numeric, errors="coerce")

                if detail:
                    blocks = []
                    for var in cols:
                        s = numeric[var].dropna()
                        if s.empty:
                            continue
                        q = s.quantile([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
                        blocks.append(
                            f"{var}\n" + "─" * 44
                            + f"\n  Obs      = {len(s):,}\n  Mean     = {s.mean():.6g}"
                            + f"\n  Std. dev = {s.std():.6g}\n  Min      = {s.min():.6g}"
                            + f"\n  Max      = {s.max():.6g}\n"
                            + "\n".join(f"  {p * 100:>5.0f}%   = {v:.6g}" for p, v in q.items())
                            + f"\n  Skewness = {s.skew():.6g}\n  Kurtosis = {s.kurtosis() + 3:.6g}"
                        )
                    out = "\n\n".join(blocks) if blocks else "No numeric observations."
                else:
                    summary = numeric.describe().T
                    rows = [
                        "    Variable |        Obs        Mean    Std. dev.       Min        Max",
                        "-------------+---------------------------------------------------------",
                    ]
                    for var, row in summary.iterrows():
                        rows.append(
                            f"{var:>12} | {int(row['count']):10,d} {row['mean']:11.4f} "
                            f"{row['std']:11.4f} {row['min']:10.4f} {row['max']:10.4f}"
                        )
                    out = "\n".join(rows)

            elif op == "count":
                out = f"  {len(self.data):,}"

            elif op == "list":
                vars_req = [
                    v.strip(",")
                    for v in parts[1:]
                    if v.strip(",") and not v.strip(",").isdigit()
                ]
                self.check_vars(vars_req)
                n = next((int(v.strip(",")) for v in parts[1:] if v.strip(",").isdigit()), 50)
                df_sub = (self.data[vars_req] if vars_req else self.data).head(n).copy()
                obs_nums = self.data.attrs.get("_mystata_obs_numbers")
                df_sub.index = (
                    obs_nums[: len(df_sub)] if obs_nums is not None else np.arange(1, len(df_sub) + 1)
                )
                out = df_sub.to_string(index=True)

            elif op in ("correlate", "corr"):
                cols = [
                    c.strip(",")
                    for c in (parts[1:] if len(parts) > 1 else self.data.select_dtypes(include="number").columns)
                ]
                self.check_vars(cols)
                corr = self.data[cols].apply(pd.to_numeric, errors="coerce").corr()
                w = max(10, max((len(str(c)) for c in cols), default=8) + 2)
                rows = [
                    "             |" + "".join(f"{str(c):>{w}}" for c in cols),
                    "-------------+" + "─" * (w * len(cols)),
                ]
                for var in cols:
                    cells = "".join(
                        f"{' .' if pd.isna(corr.loc[var, o]) else f'{corr.loc[var, o]:.4f}':>{w}}"
                        for o in cols
                    )
                    rows.append(f"{str(var):>12} |{cells}")
                out = "\n".join(rows)

            elif op in ("regress", "reg"):
                clean_tokens = [p.rstrip(",") for p in parts[1:] if not p.startswith(",")]
                if len(clean_tokens) < 2:
                    raise ValueError("Use: regress y x1 x2 ...")
                yname, xnames = clean_tokens[0], clean_tokens[1:]
                self.check_vars([yname] + xnames)
                sample = self.data[[yname] + xnames].apply(pd.to_numeric, errors="coerce").dropna()
                if len(sample) <= len(xnames) + 1:
                    raise ValueError("Not enough complete observations.")

                X = sm.add_constant(sample[xnames], has_constant="add")
                model = sm.OLS(sample[yname], X).fit()
                self.model, self.model_y, self.model_x, self.model_sample = model, yname, xnames, sample
                ci = model.conf_int()

                lines = [
                    "      Source |       SS           df       MS              "
                    f"Number of obs   = {int(model.nobs):>10,d}",
                    "-------------+----------------------------------           "
                    f"F({int(model.df_model)}, {int(model.df_resid)})      = {model.fvalue:>10.2f}",
                    f"       Model | {model.ess:12.4f} {int(model.df_model):10d} "
                    f"{model.ess / model.df_model if model.df_model else np.nan:12.4f}           "
                    f"Prob > F        = {model.f_pvalue:>10.4f}",
                    f"    Residual | {model.ssr:12.4f} {int(model.df_resid):10d} "
                    f"{model.ssr / model.df_resid if model.df_resid else np.nan:12.4f}           "
                    f"R-squared       = {model.rsquared:>10.4f}",
                    "-------------+----------------------------------           "
                    f"Adj R-squared   = {model.rsquared_adj:>10.4f}",
                    f"       Total | {model.centered_tss:12.4f} {int(model.nobs - 1):10d} "
                    f"{model.centered_tss / (model.nobs - 1):12.4f}           "
                    f"Root MSE        = {np.sqrt(model.mse_resid):>10.4f}",
                    "",
                    "─" * 78,
                    f"{yname:>12} | Coefficient  Std. err.      t    P>|t|     [95% conf. interval]",
                    "-------------+----------------------------------------------------------------",
                ]
                for name in model.params.index:
                    lo, hi = ci.loc[name]
                    disp_name = "_cons" if name == "const" else str(name)
                    lines.append(
                        f"{disp_name:>12} | {model.params[name]:11.4f} {model.bse[name]:11.4f} "
                        f"{model.tvalues[name]:7.2f} {model.pvalues[name]:8.4f} "
                        f"{lo:11.4f} {hi:11.4f}"
                    )
                lines.append("─" * 78)
                out = "\n".join(lines)

            # POSTESTIMATION PREDICTION: predict [type] newvar, [xb | residuals | stdp | stdf]
            elif op == "predict":
                self.require_model()
                tokens = [t.rstrip(",") for t in parts[1:] if t != ","]
                if not tokens:
                    raise ValueError("Use: predict [type] newvar, [xb | residuals | stdp | stdf]")

                valid_types = {"byte", "int", "long", "float", "double", "str"}
                option_tokens = {"xb", "res", "resid", "residual", "residuals", "stdp", "stdf"}

                var_type = None
                newvar = None
                stat_opt = "xb"

                for tok in tokens:
                    low = tok.lower()
                    if low in option_tokens:
                        stat_opt = low
                    elif low in valid_types and newvar is None and var_type is None:
                        var_type = low
                    elif newvar is None:
                        newvar = tok

                if not newvar:
                    raise ValueError("Specify a new variable name, e.g. predict yhat, xb")
                if not re.match(r"^[A-Za-z_][\w]*$", newvar):
                    raise ValueError(f"Invalid variable name: {newvar}")
                if newvar in original_data.columns:
                    raise ValueError(f"variable {newvar} already defined")

                full_x_frame = original_data[self.model_x].apply(pd.to_numeric, errors="coerce")
                valid_mask = full_x_frame.notna().all(axis=1)
                X_full = sm.add_constant(full_x_frame.loc[valid_mask], has_constant="add", prepend=True)
                exog_names = list(self.model.model.exog_names)
                if "const" in exog_names and "const" not in X_full.columns:
                    X_full.insert(0, "const", 1.0)
                X_full = X_full[exog_names]

                pred_obj = self.model.get_prediction(X_full)
                sf = pred_obj.summary_frame(alpha=0.05)

                if stat_opt in ("xb",):
                    series_vals = sf["mean"]
                    lbl = f"Linear prediction ({self.model_y})"
                    msg_hdr = "(option xb assumed; fitted values)"
                elif stat_opt in ("res", "resid", "residual", "residuals"):
                    if self.model_y not in original_data.columns:
                        raise ValueError(f"Dependent variable {self.model_y} not in dataset")
                    y_full = pd.to_numeric(original_data.loc[valid_mask, self.model_y], errors="coerce")
                    series_vals = y_full - sf["mean"]
                    lbl = f"Residuals ({self.model_y} - yhat)"
                    msg_hdr = "(residuals)"
                elif stat_opt == "stdp":
                    series_vals = sf["mean_se"]
                    lbl = f"S.E. of linear prediction ({self.model_y})"
                    msg_hdr = "(S.E. of prediction)"
                elif stat_opt == "stdf":
                    series_vals = np.sqrt(float(self.model.mse_resid) + (sf["mean_se"] ** 2))
                    lbl = f"S.E. of forecast ({self.model_y})"
                    msg_hdr = "(S.E. of forecast)"
                else:
                    raise ValueError(f"Unknown predict option: {stat_opt}")

                target_df = original_data if temporary_subset else self.data
                target_df[newvar] = np.nan
                target_df.loc[valid_mask, newvar] = series_vals.to_numpy()
                if var_type in ("byte", "int", "long"):
                    target_df[newvar] = target_df[newvar].round().astype("Int64")

                self._set_variable_label(newvar, lbl)
                self.selected_variable = newvar
                n_gen = int(target_df[newvar].notna().sum())
                n_mis = int(target_df[newvar].isna().sum())
                out = f"{msg_hdr}\n({n_gen:,} nonmissing values generated; {n_mis:,} missing)"

            elif op in ("residuals", "resid"):
                self.require_model()
                name = parts[1].rstrip(",") if len(parts) > 1 else "ehat"
                target_df = original_data if temporary_subset else self.data
                target_df[name] = np.nan
                target_df.loc[self.model_sample.index, name] = self.model.resid
                self._set_variable_label(name, f"Residuals ({self.model_y})")
                self.selected_variable = name
                out = f"(residuals stored in {name})"

            elif op == "estat":
                self.require_model()
                if len(parts) < 2:
                    raise ValueError("Use: estat vif | normality | hettest | dw | bgodfrey")
                sub = parts[1].rstrip(",").lower()
                if sub == "vif":
                    exog, names = self.model.model.exog, self.model.model.exog_names
                    rows = ["    Variable |       VIF       1/VIF", "-------------+----------------------"]
                    for i, n in enumerate(names):
                        if n.lower() != "const":
                            v = variance_inflation_factor(exog, i)
                            rows.append(f"{n:>12} | {v:9.2f} {1.0 / v:11.6f}")
                    out = "\n".join(rows)
                elif sub == "normality":
                    jb, p, _, _ = jarque_bera(self.model.resid)
                    out = f"Jarque-Bera normality test: Chi2 = {jb:.4f}, Prob > Chi2 = {p:.4f}"
                elif sub == "hettest":
                    lm, lm_p, _, _ = het_breuschpagan(self.model.resid, self.model.model.exog)
                    out = (
                        "Breusch-Pagan / Cook-Weisberg test for heteroskedasticity\n"
                        f"  chi2(1)     = {lm:8.2f}\n"
                        f"  Prob > chi2 = {lm_p:8.4f}"
                    )
                elif sub == "dw":
                    out = f"Durbin-Watson d-statistic = {durbin_watson(self.model.resid):.6f}"
                elif sub == "bgodfrey":
                    lag = int(parts[2].rstrip(",")) if len(parts) > 2 else 1
                    lm, lm_p, _, _ = acorr_breusch_godfrey(self.model, nlags=lag)
                    out = f"Breusch-Godfrey LM test (lag {lag}): chi2 = {lm:.4f}, Prob > chi2 = {lm_p:.4f}"
                else:
                    raise ValueError(f"Unknown estat subcommand: {sub}")

            elif op in ("generate", "gen"):
                match = re.match(
                    r"^(?:generate|gen)\s+([A-Za-z_][\w]*)\s*=\s*(.+)$",
                    " ".join(parts),
                    re.I,
                )
                if not match:
                    raise ValueError("Use: generate newvar = expression")
                newvar, expr = match.groups()
                if newvar in self.data.columns:
                    raise ValueError(f"variable {newvar} already defined")
                vals = self.data.eval(self._translate_stata_expr(expr), engine="python")
                if qualifier_used:
                    self.data[newvar] = np.nan
                    self.data.iloc[selected_rows, self.data.columns.get_loc(newvar)] = (
                        vals.iloc[selected_rows] if isinstance(vals, pd.Series) else vals
                    )
                else:
                    self.data[newvar] = vals
                self._set_variable_label(newvar, f"= {expr.strip()}")
                self.selected_variable = newvar
                miss = int(self.data[newvar].isna().sum())
                out = f"({miss} missing values generated)" if miss else f"({newvar} generated)"

            elif op == "replace":
                match = re.match(
                    r"^replace\s+([A-Za-z_][\w]*)\s*=\s*(.+)$",
                    " ".join(parts),
                    re.I,
                )
                if not match:
                    raise ValueError("Use: replace oldvar = expression [if ...]")
                var, expr = match.groups()
                self.check_vars([var])
                vals = self.data.eval(self._translate_stata_expr(expr), engine="python")
                if qualifier_used:
                    self.data.iloc[selected_rows, self.data.columns.get_loc(var)] = (
                        vals.iloc[selected_rows] if isinstance(vals, pd.Series) else vals
                    )
                    count_changed = len(selected_rows)
                else:
                    self.data[var] = vals
                    count_changed = len(self.data)
                out = f"({count_changed:,} real changes made)"

            elif op == "drop":
                if qualifier_used and len(parts) == 1:
                    before = len(self.data)
                    keep_mask = np.ones(before, dtype=bool)
                    keep_mask[selected_rows] = False
                    self.data = self.data.iloc[keep_mask].reset_index(drop=True)
                    out = f"({before - len(self.data):,} observations deleted)"
                else:
                    cols = [c.strip(",") for c in parts[1:]]
                    self.check_vars(cols)
                    self.data.drop(columns=cols, inplace=True)
                    out = f"({len(cols)} variable(s) dropped)"

            elif op == "keep":
                if qualifier_used and len(parts) == 1:
                    before = len(self.data)
                    self.data = self.data.iloc[selected_rows].reset_index(drop=True)
                    out = f"({before - len(self.data):,} observations deleted)"
                else:
                    cols = [c.strip(",") for c in parts[1:]]
                    self.check_vars(cols)
                    self.data = self.data[cols].copy()
                    out = f"({len(self.data.columns)} variable(s) kept)"

            elif op == "twoway":
                opts = self._parse_options_tail(raw)
                plot_exprs = re.findall(r"\(([^()]+)\)", raw)
                if not plot_exprs:
                    tokens = [t.rstrip(",") for t in parts[1:] if not t.startswith("title(")]
                    if len(tokens) >= 3 and tokens[0].lower() in ("scatter", "line"):
                        plot_exprs = [" ".join(tokens)]
                    else:
                        raise ValueError(
                            'Use: twoway (scatter y x) (line yhat x), [title("...")]'
                        )

                parsed_plots = []
                for p_expr in plot_exprs:
                    ptoks = p_expr.strip().split()
                    if len(ptoks) < 3 or ptoks[0].lower() not in ("scatter", "line"):
                        raise ValueError(f"Unsupported twoway plot: ({p_expr})")
                    ptype = ptoks[0].lower()
                    y_col, x_col = ptoks[1], ptoks[2]
                    self.check_vars([y_col, x_col])
                    parsed_plots.append((ptype, y_col, x_col))

                self.make_twoway_graph(parsed_plots, title=opts["title"])
                out = f"(twoway graph saved to {GRAPH_FOLDER})"

            elif op in ("histogram", "hist"):
                if len(parts) < 2:
                    raise ValueError("Use: histogram variable")
                var = parts[1].rstrip(",")
                self.check_vars([var])
                self.make_graph("histogram", var)
                out = f"(histogram saved to {GRAPH_FOLDER})"

            elif op == "scatter":
                if len(parts) < 3:
                    raise ValueError("Use: scatter yvar xvar")
                y_col, x_col = parts[1].rstrip(","), parts[2].rstrip(",")
                self.check_vars([y_col, x_col])
                self.make_graph("scatter", y_col, x_col)
                out = f"(scatter plot saved to {GRAPH_FOLDER})"

            elif op == "line":
                if len(parts) < 3:
                    raise ValueError("Use: line yvar xvar")
                y_col, x_col = parts[1].rstrip(","), parts[2].rstrip(",")
                self.check_vars([y_col, x_col])
                self.make_graph("line", y_col, x_col)
                out = f"(line graph saved to {GRAPH_FOLDER})"

            elif op == "avplot":
                self.require_model()
                self.make_graph("actual")
                out = f"(actual vs fitted graph saved to {GRAPH_FOLDER})"

            elif op == "rvfplot":
                self.require_model()
                self.make_graph("residual")
                out = f"(residual vs fitted graph saved to {GRAPH_FOLDER})"

            elif op in ("browse", "edit"):
                self.show_data_editor()
                out = "Data Editor opened."

            elif op == "save":
                self.save_dataset()
                out = "Save dialog opened."

            else:
                raise ValueError(f'unrecognized command: "{op}"')

            self.set_output(raw, out)

        except Exception as exc:
            self.set_output(raw, str(exc), is_error=True)

        finally:
            if temporary_subset:
                self.data = original_data

    # =========================================================================
    # GRAPH & TWOWAY ENGINE
    # =========================================================================

    def make_twoway_graph(self, plots, title=None):
        fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=130)
        fig.patch.set_facecolor("#f5f7fa")
        ax.set_facecolor("#ffffff")
        ax.grid(True, linestyle="--", alpha=0.35, color="#9aa5b1")

        palette = ["#2b6cb0", "#c53030", "#2f855a", "#805ad5", "#d69e2e"]

        for idx, (ptype, y_col, x_col) in enumerate(plots):
            color = palette[idx % len(palette)]
            sub = self.data[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
            leg_label = f"{ptype} {y_col} {x_col}"

            if ptype == "scatter":
                ax.scatter(sub[x_col], sub[y_col], color=color, alpha=0.75, s=24, label=leg_label)
            elif ptype == "line":
                sub_sorted = sub.sort_values(by=x_col)
                ax.plot(
                    sub_sorted[x_col],
                    sub_sorted[y_col],
                    color=color,
                    linewidth=1.8,
                    label=leg_label,
                )

        first_type, first_y, first_x = plots[0]
        ax.set_xlabel(first_x)
        ax.set_ylabel(first_y)
        ax.set_title(title or f"Twoway: {', '.join(f'{t}({y},{x})' for t, y, x in plots)}")
        if len(plots) > 1:
            ax.legend(fontsize="small")

        fig.tight_layout()
        out_path = os.path.join(GRAPH_FOLDER, "twoway_latest.png")
        fig.savefig(out_path)
        plt.close(fig)

        self.graph_title.text = "GRAPH — TWOWAY"
        self.graph_image.source = out_path
        self.graph_image.reload()
        self.graph_splitter.height = dp(245)
        self.switch_workspace_tab("Results")

    def make_graph(self, kind, yvar=None, xvar=None):
        fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=130)
        fig.patch.set_facecolor("#f5f7fa")
        ax.set_facecolor("#ffffff")
        ax.grid(True, linestyle="--", alpha=0.35, color="#9aa5b1")

        if kind == "histogram":
            s = pd.to_numeric(self.data[yvar], errors="coerce").dropna()
            ax.hist(s, bins="auto", color="#2b6cb0", edgecolor="#1a365d", alpha=0.85)
            ax.set_xlabel(yvar)
            ax.set_ylabel("Frequency")
            ax.set_title(f"Histogram of {yvar}")

        elif kind == "scatter":
            sub = self.data[[xvar, yvar]].apply(pd.to_numeric, errors="coerce").dropna()
            ax.scatter(sub[xvar], sub[yvar], color="#2b6cb0", alpha=0.75, s=24)
            ax.set_xlabel(xvar)
            ax.set_ylabel(yvar)
            ax.set_title(f"{yvar} vs {xvar}")

        elif kind == "line":
            sub = self.data[[xvar, yvar]].apply(pd.to_numeric, errors="coerce").dropna().sort_values(xvar)
            ax.plot(sub[xvar], sub[yvar], color="#2b6cb0", linewidth=1.6)
            ax.set_xlabel(xvar)
            ax.set_ylabel(yvar)
            ax.set_title(f"{yvar} over {xvar}")

        elif kind == "actual":
            fitted = self.model.fittedvalues
            actual = self.model.model.endog
            ax.scatter(fitted, actual, color="#2b6cb0", alpha=0.75, s=24)
            lims = [min(fitted.min(), actual.min()), max(fitted.max(), actual.max())]
            ax.plot(lims, lims, "r--", linewidth=1.2)
            ax.set_xlabel("Fitted values")
            ax.set_ylabel(self.model_y)
            ax.set_title("Actual vs Fitted Values")

        elif kind == "residual":
            fitted = self.model.fittedvalues
            resid = self.model.resid
            ax.scatter(fitted, resid, color="#2b6cb0", alpha=0.75, s=24)
            ax.axhline(0, color="#c53030", linestyle="--", linewidth=1.2)
            ax.set_xlabel("Fitted values")
            ax.set_ylabel("Residuals")
            ax.set_title("Residuals vs Fitted Values")

        fig.tight_layout()
        out_path = os.path.join(GRAPH_FOLDER, f"{kind}_latest.png")
        fig.savefig(out_path)
        plt.close(fig)

        self.graph_title.text = f"GRAPH — {kind.upper()}"
        self.graph_image.source = out_path
        self.graph_image.reload()
        self.graph_splitter.height = dp(245)
        self.switch_workspace_tab("Results")

    def hide_graph(self, *_):
        self.graph_splitter.height = 0

    def help_text(self):
        return (
            "DANI STATA COMMAND REFERENCE\n"
            "────────────────────────────────────────────────────────────────────\n"
            "Estimation & Postestimation:\n"
            "  regress y x1 x2 [if ...]             OLS linear regression\n"
            "  predict [type] newvar, [xb|resid|stdp|stdf]\n"
            "                                       Generate predictions/residuals\n"
            "  estat vif | normality | hettest | dw | bgodfrey\n"
            "  avplot / rvfplot                     Actual vs fitted / Residual plots\n\n"
            "Graphics:\n"
            "  twoway (scatter y x) (line yhat x), [title(\"...\")]\n"
            "  histogram var  |  scatter y x  |  line y x\n\n"
            "Data Management:\n"
            "  open / save / clear  |  describe  |  codebook  |  summarize, detail\n"
            "  tabulate var  |  correlate [vars]  |  list [vars] [in 1/20]\n"
            "  generate newvar = expr  |  replace var = expr [if ...]  |  drop / keep"
        )


if __name__ == "__main__":
    DaniStataApp().run()
