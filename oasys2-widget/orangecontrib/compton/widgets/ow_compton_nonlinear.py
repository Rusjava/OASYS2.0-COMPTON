"""
Compton Source (non-linear)
===========================

Non-linear (multi-harmonic) laser-electron Compton (Thomson) X-ray source widget
for OASYS 2.0 / shadow4.  It models the non-linear harmonics (order >= 2) with
the laser intensity carried through every spectral quantity.

Discovered automatically into the "Compton Sources" toolbox category by the
existing ``orangecontrib.compton.widgets`` entry point.
"""

import sys
import time

import numpy

from orangewidget import gui
from orangewidget.settings import Setting
from orangewidget.widget import Output

from oasys2.widget import gui as oasysgui
from oasys2.widget.widget import OWAction
from oasys2.widget.util.widget_util import EmittingStream
from oasys2.widget.gui import Styles
from oasys2.canvas.util.canvas_util import add_widget_parameters_to_module

from orangecontrib.shadow4.util.shadow4_objects import ShadowData
from orangecontrib.shadow4.widgets.gui.ow_generic_element import GenericElement

from shadow4.beamline.s4_beamline import S4Beamline
from shadow4.tools.logger import set_verbose

from orangecontrib.shadow4.util.shadow4_util import TriggerToolsDecorator
from oasys2.widget.util.widget_objects import TriggerIn

from compton.nonlinear_light_source import NonLinearComptonLightSource
from compton.electron_bunch import E


# Help page resolved by the canvas "?" button / context-menu "Help" via the
# orange.canvas.help entry point in help_provider.py.
HELP_REF = "compton_nonlinear.html"


class OWComptonNonLinear(GenericElement, TriggerToolsDecorator):
    name = "Compton Source (non-linear)"
    description = "Shadow Source: Non-linear Laser-Electron Compton (Thomson) Source"
    icon = "icons/nonlinear_compton.png"
    priority = 2

    class Inputs:
        trigger = TriggerToolsDecorator.get_trigger_input()

    class Outputs:
        shadow_data = Output("Shadow Data", ShadowData, default=True, auto_summary=False)
        trigger = TriggerToolsDecorator.get_trigger_output()

    # ------------------------------------------------------------------ #
    # Monte Carlo                                                        #
    # ------------------------------------------------------------------ #
    number_of_rays = Setting(5000)
    seed = Setting(5676561)

    # ------------------------------------------------------------------ #
    # Electron bunch                                                     #
    # ------------------------------------------------------------------ #
    electron_energy_MeV = Setting(50.0)
    electron_charge_nC = Setting(0.2)
    electron_energy_spread = Setting(1.25)  # x1e-3
    electron_length_mm = Setting(1.5)
    emittance_x_um = Setting(0.5)           # x1e-6 m*rad (rms normalized)
    emittance_y_um = Setting(0.5)
    betax_mm = Setting(20.0)                # x1e-3 m
    betay_mm = Setting(20.0)

    # ------------------------------------------------------------------ #
    # Laser pulse                                                        #
    # ------------------------------------------------------------------ #
    laser_photon_energy_eV = Setting(1.204)
    laser_pulse_energy_mJ = Setting(100.0)  # x1e-3 J
    laser_length_mm = Setting(1.5)
    laser_rayleigh_mm = Setting(0.35)
    laser_repetition_rate_Hz = Setting(1000.0)
    crossing_angle_deg = Setting(2.979)     # 0.052 rad
    laser_polarization_ksi1 = Setting(1.0)
    laser_polarization_ksi2 = Setting(0.0)
    laser_polarization_ksi3 = Setting(0.0)

    # ------------------------------------------------------------------ #
    # Ray generation / physics                                            #
    # ------------------------------------------------------------------ #
    order_number = Setting(1)
    ray_x_angle_range_mrad = Setting(0.5)   # x1e-3 rad
    ray_y_angle_range_mrad = Setting(0.5)
    min_energy_keV = Setting(44.0)
    max_energy_keV = Setting(48.0)

    use_emittance_spread = Setting(0)

    precision = Setting(0.001)
    np_geometric_factor = Setting(50000)
    np_emittance = Setting(30000)

    def __init__(self):
        super().__init__(show_automatic_box=False, has_footprint=False)

        self.runaction = OWAction("Run Shadow4/Source", self)
        self.runaction.triggered.connect(self.run_shadow4)
        self.addAction(self.runaction)

        button_box = oasysgui.widgetBox(self.controlArea, "", addSpace=False, orientation="horizontal",
                                        width=self.CONTROL_AREA_WIDTH - 5)
        button = gui.button(button_box, self, "Run Shadow4/Source", callback=self.run_shadow4)
        button.setStyleSheet(Styles.button_blue)
        button = gui.button(button_box, self, "Reset Fields", callback=self.call_reset_settings)
        button.setStyleSheet(Styles.button_red)

        self.controlArea.setFixedWidth(self.CONTROL_AREA_WIDTH)

        tabs_setting = oasysgui.tabWidget(self.controlArea)
        tabs_setting.setFixedHeight(self.TABS_AREA_HEIGHT)
        tabs_setting.setFixedWidth(self.CONTROL_AREA_WIDTH - 5)

        tab_mc = oasysgui.createTabPage(tabs_setting, "General")
        tab_el = oasysgui.createTabPage(tabs_setting, "Electron Beam")
        tab_la = oasysgui.createTabPage(tabs_setting, "Laser")
        tab_ray = oasysgui.createTabPage(tabs_setting, "Ray Generation")

        # -------------------------------------------------------------- #
        # Monte Carlo                                                     #
        # -------------------------------------------------------------- #
        box_mc = oasysgui.widgetBox(tab_mc, "Monte Carlo", addSpace=True, orientation="vertical", height=160)
        oasysgui.lineEdit(box_mc, self, "number_of_rays", "Number of Random Rays", labelWidth=260,
                          valueType=int, orientation="horizontal", tooltip="number_of_rays")
        oasysgui.lineEdit(box_mc, self, "seed", "Seed (0=clock)", labelWidth=260, valueType=int,
                          orientation="horizontal", tooltip="seed")

        box_physics = oasysgui.widgetBox(tab_mc, "Physics", addSpace=True, orientation="vertical", height=160)
        oasysgui.lineEdit(box_physics, self, "order_number",
                          "Harmonic order number", labelWidth=260, valueType=int,
                          orientation="horizontal", tooltip="order_number")
        oasysgui.lineEdit(box_physics, self, "use_emittance_spread",
                          "Emittance spread (0=off, 1=on)", labelWidth=260, valueType=int,
                          orientation="horizontal", tooltip="use_emittance_spread")

        # -------------------------------------------------------------- #
        # Electron bunch                                                  #
        # -------------------------------------------------------------- #
        box_el = oasysgui.widgetBox(tab_el, "", addSpace=True, orientation="vertical", height=550)
        oasysgui.lineEdit(box_el, self, "electron_energy_MeV", "Electron energy [MeV]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="electron_energy_MeV")
        oasysgui.lineEdit(box_el, self, "electron_charge_nC", "Bunch charge [nC]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="electron_charge_nC")
        oasysgui.lineEdit(box_el, self, "electron_energy_spread",
                          "Relative energy spread (rms) [x1e-3]", labelWidth=260, valueType=float,
                          orientation="horizontal", tooltip="electron_energy_spread")
        oasysgui.lineEdit(box_el, self, "electron_length_mm", "Bunch semi-length [mm]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="electron_length_mm")
        oasysgui.lineEdit(box_el, self, "emittance_x_um", "rms normalized emittance X [um*rad]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="emittance_x_um")
        oasysgui.lineEdit(box_el, self, "emittance_y_um", "rms normalized emittance Y [um*rad]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="emittance_y_um")
        oasysgui.lineEdit(box_el, self, "betax_mm", "Beta function X [mm]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="betax_mm")
        oasysgui.lineEdit(box_el, self, "betay_mm", "Beta function Y [mm]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="betay_mm")

        # -------------------------------------------------------------- #
        # Laser                                                           #
        # -------------------------------------------------------------- #
        box_la = oasysgui.widgetBox(tab_la, "", addSpace=True, orientation="vertical", height=550)
        oasysgui.lineEdit(box_la, self, "laser_photon_energy_eV", "Photon energy [eV]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="laser_photon_energy_eV")
        oasysgui.lineEdit(box_la, self, "laser_pulse_energy_mJ", "Pulse energy [mJ]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="laser_pulse_energy_mJ")
        oasysgui.lineEdit(box_la, self, "laser_length_mm", "Pulse semi-length [mm]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="laser_length_mm")
        oasysgui.lineEdit(box_la, self, "laser_rayleigh_mm", "Rayleigh length [mm]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="laser_rayleigh_mm")
        oasysgui.lineEdit(box_la, self, "laser_repetition_rate_Hz", "Repetition rate [Hz]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="laser_repetition_rate_Hz")
        oasysgui.lineEdit(box_la, self, "crossing_angle_deg", "Crossing angle [deg]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="crossing_angle_deg")

        box_pol = oasysgui.widgetBox(box_la, "Laser polarization (Stokes)", addSpace=True,
                                     orientation="vertical", height=130)
        oasysgui.lineEdit(box_pol, self, "laser_polarization_ksi1", "ksi1 (linear horizontal)", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="laser_polarization_ksi1")
        oasysgui.lineEdit(box_pol, self, "laser_polarization_ksi2", "ksi2 (linear diagonal)", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="laser_polarization_ksi2")
        oasysgui.lineEdit(box_pol, self, "laser_polarization_ksi3", "ksi3 (circular)", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="laser_polarization_ksi3")

        # -------------------------------------------------------------- #
        # Ray generation                                                  #
        # -------------------------------------------------------------- #
        box_ray = oasysgui.widgetBox(tab_ray, "", addSpace=True, orientation="vertical", height=550)
        oasysgui.lineEdit(box_ray, self, "ray_x_angle_range_mrad", "Ray angle range X [mrad]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="ray_x_angle_range_mrad")
        oasysgui.lineEdit(box_ray, self, "ray_y_angle_range_mrad", "Ray angle range Y [mrad]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="ray_y_angle_range_mrad")
        oasysgui.lineEdit(box_ray, self, "min_energy_keV", "Minimum photon energy [keV]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="min_energy_keV")
        oasysgui.lineEdit(box_ray, self, "max_energy_keV", "Maximum photon energy [keV]", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="max_energy_keV")
        oasysgui.lineEdit(box_ray, self, "precision", "Integration precision", labelWidth=260,
                          valueType=float, orientation="horizontal", tooltip="precision")
        oasysgui.lineEdit(box_ray, self, "np_geometric_factor", "Geometric-factor points", labelWidth=260,
                          valueType=int, orientation="horizontal", tooltip="np_geometric_factor")
        oasysgui.lineEdit(box_ray, self, "np_emittance", "Emittance Monte-Carlo points", labelWidth=260,
                          valueType=int, orientation="horizontal", tooltip="np_emittance")

    # ------------------------------------------------------------------ #
    # light source                                                       #
    # ------------------------------------------------------------------ #

    def get_lightsource(self):
        try:
            name = self.getNode().title
        except Exception:
            name = "Compton Source (non-linear)"

        return NonLinearComptonLightSource(
            name=name,
            nrays=self.number_of_rays,
            seed=self.seed,
            electron_energy_MeV=self.electron_energy_MeV,
            electron_charge_nC=self.electron_charge_nC,
            electron_energy_spread=self.electron_energy_spread * 1e-3,
            electron_length_m=self.electron_length_mm * 1e-3,
            emittance_x=self.emittance_x_um * 1e-6,
            emittance_y=self.emittance_y_um * 1e-6,
            betax=self.betax_mm * 1e-3,
            betay=self.betay_mm * 1e-3,
            laser_photon_energy_eV=self.laser_photon_energy_eV,
            laser_pulse_energy_J=self.laser_pulse_energy_mJ * 1e-3,
            laser_length_m=self.laser_length_mm * 1e-3,
            laser_rayleigh_m=self.laser_rayleigh_mm * 1e-3,
            laser_repetition_rate=self.laser_repetition_rate_Hz,
            crossing_angle_rad=numpy.radians(self.crossing_angle_deg),
            laser_polarization=(self.laser_polarization_ksi1,
                                self.laser_polarization_ksi2,
                                self.laser_polarization_ksi3),
            ray_x_angle_range=self.ray_x_angle_range_mrad * 1e-3,
            ray_y_angle_range=self.ray_y_angle_range_mrad * 1e-3,
            min_energy_J=self.min_energy_keV * 1e3 * E,
            max_energy_J=self.max_energy_keV * 1e3 * E,
            order_number=self.order_number,
            use_emittance_spread=bool(self.use_emittance_spread),
            precision=self.precision,
            np_geometric_factor=self.np_geometric_factor,
            np_emittance=self.np_emittance,
        )

    # ------------------------------------------------------------------ #
    # run                                                                #
    # ------------------------------------------------------------------ #

    @Inputs.trigger
    def set_trigger_parameters_for_optics(self, trigger):
        super(OWComptonNonLinear, self).set_trigger_parameters_for_optics(trigger)

    def run_shadow4(self, scanning_data: ShadowData.ScanningData = None):
        try:
            set_verbose()
            self.shadow_output.setText("")
            sys.stdout = EmittingStream(textWritten=self._write_stdout)

            self._set_plot_quality()

            self.progressBarInit()

            light_source = self.get_lightsource()

            # script
            script = light_source.to_python_code()
            script += "\n\n# test plot\nfrom srxraylib.plot.gol import plot_scatter"
            script += "\nrays = beam.get_rays()"
            script += "\nplot_scatter(1e6 * rays[:, 0], 1e6 * rays[:, 2], title='(X,Z) in microns')"
            self.shadow4_script.set_code(script)

            print(light_source.info())

            self.progressBarSet(5)

            t00 = time.time()
            output_beam = light_source.get_beam()
            t11 = time.time() - t00
            print("***** time for %d rays: %f s, %f min, " % (self.number_of_rays, t11, t11 / 60))

            self._plot_results(output_beam, None, progressBarValue=80)

            self.progressBarFinished()

            output_data = ShadowData(beam=output_beam,
                                     number_of_rays=self.number_of_rays,
                                     beamline=S4Beamline(light_source=light_source))
            output_data.scanning_data = scanning_data

            self.Outputs.shadow_data.send(output_data)
            self.Outputs.trigger.send(TriggerIn(new_object=True))
        except Exception as exception:
            try:
                self._initialize_tabs()
            except Exception:
                pass
            self.prompt_exception(exception)


add_widget_parameters_to_module(__name__)
