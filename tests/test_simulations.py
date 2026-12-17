import os
import pytest
import numpy as np
from numpy.testing import assert_allclose

import emg3d
from emg3d import simulations

from . import alternatives, helpers


# Soft dependencies
try:
    import xarray
except ImportError:
    xarray = None
try:
    import discretize
except ImportError:
    discretize = None
try:
    import h5py
except ImportError:
    h5py = None


# Random number generator.
rng = np.random.default_rng()


@pytest.mark.filterwarnings("ignore:.*lead to deadlocks*:DeprecationWarning")
@pytest.mark.skipif(xarray is None, reason="xarray not installed.")
class TestSimulation():
    if xarray is not None:
        # Create a simple survey

        # Sources: 1 Electric Dipole, 1 Magnetic Dipole, 1 Electric Wire.
        s1 = emg3d.TxElectricDipole((0, 1000, -950, 0, 0))
        s2 = emg3d.TxMagneticDipole((0, 3000, -950, 90, 0))
        s3 = emg3d.TxElectricWire(
                ([0, 4900, -950], [-20, 5000, -950], [20, 5100, -950]))
        sources = emg3d.surveys.txrx_lists_to_dict([s1, s2, s3])

        # Receivers: 1 Electric Point, 1 Magnetic Point
        e_rec = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.RxElectricPoint,
                (np.arange(6)*1000, 0, -1000, 0, 0))
        m_rec = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.RxMagneticPoint,
                (np.arange(6)*1000, 0, -1000, 90, 0))
        receivers = emg3d.surveys.txrx_lists_to_dict([e_rec, m_rec])

        # Frequencies
        frequencies = (1.0, 2.0)

        survey = emg3d.Survey(
                sources, receivers, frequencies, name='TestSurv',
                noise_floor=1e-15, relative_error=0.05)

        # Create a simple grid and model
        grid = emg3d.TensorMesh(
                [np.ones(32)*250, np.ones(16)*500, np.ones(16)*500],
                np.array([-1250, -1250, -2250]))
        model = emg3d.Model(grid, 1)

        # Create a simulation, compute all fields.
        simulation = simulations.Simulation(
                survey, model, name='TestSim', max_workers=1,
                solver_opts={'maxit': 1, 'verb': 0, 'sslsolver': False,
                             'linerelaxation': False, 'semicoarsening': False},
                gridding='same')

        # Do first one single and then all together.
        simulation.get_efield('TxED-1', 'f-1')
        simulation.compute(observed=True, min_offset=1100)

    def test_same(self):
        assert self.simulation.get_model('TxMD-2', 'f-1') == self.model
        assert self.simulation.get_grid('TxEW-3', 1.0) == self.grid

    def test_fields(self, capsys):
        # Check sfield
        sfield = emg3d.get_source_field(
                self.grid, self.survey.sources['TxEW-3'], frequency=1.0)

        # Check efield
        efield, info = emg3d.solve(
                self.model, sfield, **self.simulation.solver_opts)
        assert self.simulation.get_efield('TxEW-3', 'f-1') == efield

        # See a single one
        self.simulation._dict_efield['TxEW-3'][1.0] = None
        _, _ = capsys.readouterr()
        self.simulation.get_efield('TxEW-3', 1.0)

        info = self.simulation.get_efield_info('TxEW-3', 1.0)
        assert 'MAX. ITERATION REACHED, NOT CONVERGED' in info['exit_message']

        # Check hfield
        hfield = emg3d.get_magnetic_field(self.model, efield)
        assert self.simulation.get_hfield('TxEW-3', 1.0) == hfield
        s_hfield = self.simulation.get_hfield('TxEW-3', 1.0)
        assert s_hfield == hfield
        assert_allclose(
                self.simulation._dict_efield_info[
                    'TxEW-3']['f-1']['abs_error'],
                info['abs_error'])
        assert_allclose(
                self.simulation._dict_efield_info[
                    'TxEW-3']['f-1']['rel_error'],
                info['rel_error'])
        exit = self.simulation._dict_efield_info['TxEW-3']['f-1']['exit']
        assert exit == info['exit'] == 1

        # First hfield, ensure efield/hfield get computed.
        sim = self.simulation.copy(what='all')
        sim._dict_efield['TxEW-3']['f-1'] = None
        sim.get_hfield('TxEW-3', 'f-1')
        assert sim._dict_efield['TxEW-3']['f-1'] is not None

    def test_responses(self):
        # Check min_offset were switched-off
        assert_allclose(self.simulation.data.observed[0, 0, 0].data, np.nan)
        assert_allclose(self.simulation.data.observed[0, 6, 0].data, np.nan)

        # Get efield responses
        e_resp = self.simulation.get_efield('TxMD-2', 1.0).get_receiver(
                self.survey.receivers.values())
        assert_allclose(
                self.simulation.data.synthetic[1, :6, 0].data,
                e_resp[:6], atol=1e-16)

        # Get hfield responses
        m_resp = self.simulation.get_hfield('TxMD-2', 1.0).get_receiver(
                self.survey.receivers.values())
        assert_allclose(
                self.simulation.data.synthetic[1, 6:, 0].data,
                m_resp[6:], atol=1e-16)

    def test_errors(self):
        with pytest.raises(TypeError, match='Unexpected '):
            simulations.Simulation(self.survey, self.model,
                                   unknown=True, name='Test2')

        # gridding='same' with gridding_opts.
        with pytest.raises(TypeError, match="`gridding_opts` is not permitt"):
            simulations.Simulation(
                    self.survey, self.model, name='Test',
                    gridding='same', gridding_opts={'bummer': True})

        # expand was removed in v1.10.0.
        with pytest.raises(TypeError, match="Unexpected "):
            simulations.Simulation(
                    self.survey, self.model, name='Test',
                    gridding='single', gridding_opts={'expand': [1, 2]})

    def test_reprs(self):
        test = self.simulation.__repr__()

        assert "Simulation «TestSim»" in test
        assert "Survey «TestSurv»: 3 sources; 12 receivers; 2 frequenc" in test
        assert "Model: resistivity; isotropic; 32 x 16 x 16 (8,192)" in test
        assert "Gridding: Same grid as for model" in test

        test = self.simulation._repr_html_()
        assert "Simulation «TestSim»" in test
        assert "Survey «TestSurv»:    3 sources;    12 receivers;    2" in test
        assert "Model: resistivity; isotropic; 32 x 16 x 16 (8,192)" in test
        assert "Gridding: Same grid as for model" in test

    def test_copy(self, tmpdir):
        with pytest.raises(TypeError, match="Unrecognized `what`: nothing"):
            self.simulation.copy('nothing')

        sim2 = self.simulation.copy()
        assert self.simulation.name == sim2.name
        assert self.simulation.survey.sources == sim2.survey.sources
        assert_allclose(self.simulation.get_efield('TxED-1', 1.0).field,
                        sim2.get_efield('TxED-1', 1.0).field)

        # Also check to_file()/from_file().
        sim_dict = self.simulation.to_dict('all')
        sim2 = simulations.Simulation.from_dict(sim_dict.copy())
        assert self.simulation.name == sim2.name
        assert self.simulation.survey.name == sim2.survey.name
        assert self.simulation.max_workers == sim2.max_workers
        assert self.simulation.gridding == sim2.gridding
        assert self.simulation.model == sim2.model

        del sim_dict['survey']
        with pytest.raises(KeyError, match="'survey'"):
            simulations.Simulation.from_dict(sim_dict)

        # Also check to_file()/from_file().
        self.simulation.to_file(tmpdir+'/test.npz', what='all')
        sim2 = simulations.Simulation.from_file(tmpdir+'/test.npz')
        assert self.simulation.name == sim2.name
        assert self.simulation.survey.name == sim2.survey.name
        assert self.simulation.max_workers == sim2.max_workers
        assert self.simulation.gridding == sim2.gridding
        assert self.simulation.model == sim2.model

        sim9 = simulations.Simulation.from_file(tmpdir+'/test.npz', verb=-1)
        assert sim2.name == sim9[0].name
        assert 'Data loaded from' in sim9[1]

        # Clean and ensure it is empty
        sim3 = self.simulation.copy()
        _ = sim3.misfit
        sim3.clean('all')
        assert sim3._dict_efield['TxMD-2']['f-1'] is None
        assert sim3._dict_efield_info['TxMD-2']['f-1'] is None
        with pytest.raises(TypeError, match="Unrecognized `what`: nothing"):
            sim3.clean('nothing')
        with pytest.raises(AttributeError, match="no attribute 'weights'"):
            sim3.data.weights
        with pytest.raises(AttributeError, match="no attribute 'residuals'"):
            sim3.data.residuals

    def test_dicts_provided(self):
        grids = self.simulation._dict_grid.copy()

        # dict
        sim1 = simulations.Simulation(
                self.survey, self.model, gridding='dict',
                gridding_opts=grids, name='Test2')
        m1 = sim1.get_model('TxEW-3', 1.0)
        g1 = sim1.get_grid('TxEW-3', 1.0)

        # provide
        sim2 = simulations.Simulation(
                self.survey, self.model, name='Test2',
                gridding='input', gridding_opts=grids['TxEW-3']['f-1'])
        m2 = sim2.get_model('TxEW-3', 1.0)
        g2 = sim2.get_grid('TxEW-3', 1.0)

        assert m1 == m2
        assert g1 == g2

        # to/from_dict
        sim1copy = sim1.copy()
        sim2copy = sim2.copy()
        m1c = sim1copy.get_model('TxEW-3', 1.0)
        g1c = sim1copy.get_grid('TxEW-3', 1.0)
        m2c = sim2copy.get_model('TxEW-3', 1.0)
        g2c = sim2copy.get_grid('TxEW-3', 1.0)
        assert m1 == m1c
        assert g1 == g1c
        assert m2 == m2c
        assert g2 == g2c

    def test_grid_provided(self):
        # Check bad grid
        hx = np.ones(17)*20
        grid = emg3d.TensorMesh([hx, hx, hx], (0, 0, 0))
        with pytest.warns(UserWarning, match='optimal for MG solver. Good n'):
            simulations.Simulation(self.survey, self.model, gridding='input',
                                   gridding_opts=grid)

    def test_synthetic(self):
        sim = self.simulation.copy()
        sim._dict_efield = sim._dict_initiate  # Reset
        sim.compute(observed=True, add_noise=False)
        assert_allclose(sim.data.synthetic, sim.data.observed)
        assert sim.survey.size == sim.data.observed.size

    def test_input_gradient(self):
        # Create another mesh, so there will be a difference.
        newgrid = emg3d.TensorMesh(
                [np.ones(16)*500, np.ones(8)*1000, np.ones(8)*1000],
                np.array([-1250, -1250, -2250]))

        simulation = simulations.Simulation(
                self.survey, self.model, max_workers=1,
                solver_opts={'maxit': 1, 'verb': 0, 'sslsolver': False,
                             'linerelaxation': False, 'semicoarsening': False},
                gridding='input', gridding_opts=newgrid, name='TestX')

        grad = simulation.gradient

        vec = simulation.data.residual.data.copy()
        vec *= simulation.data.weights.data
        jtvec = simulation.jtvec(vec)
        assert_allclose(grad, jtvec)

        jvec = simulation.jvec(np.ones(self.grid.shape_cells))
        assert jvec.shape == simulation.data.observed.data.shape

        # Ensure the gradient has the shape of the model, not of the input.
        assert grad.shape == self.model.shape

        sim2 = simulation.to_dict(what='all', copy=True)
        sim3 = simulation.to_dict(what='plain', copy=True)
        assert 'residual' in sim2['survey']['data'].keys()
        assert 'residual' not in sim3['survey']['data'].keys()

        # Test clean('gradient')
        simulation.clean('gradient')  # Should remove 'residual'/'bfield-dicts'
        sim5a = simulation.to_dict('all', copy=True)
        assert 'residual' in sim5a['survey']['data'].keys()
        assert 'weights' in sim5a['survey']['data'].keys()
        assert sim5a['gradient'] is None
        assert sim5a['misfit'] is None
        assert '_dict_bfield' not in sim5a.keys()

        simulation.clean('all')  # Should remove 'residual', 'bfield-dicts'
        sim5 = simulation.to_dict('all')
        assert 'residual' not in sim5['survey']['data'].keys()
        assert sim5['_dict_efield'] == sim5['_dict_efield_info']  # Empty

    def test_simulation_automatic(self, capsys):
        # Create a simple survey
        sources = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.TxElectricDipole,
                (0, [1000, 3000, 5000], -950, 0, 0))
        receivers = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.RxElectricPoint,
                ([-3000, 0, 3000], [0, 3000, 6000], -1000, 0, 0))
        frequencies = (0.1, 1.0, 10.0)

        survey = emg3d.Survey(
                sources, receivers, frequencies, name='Test',
                noise_floor=1e-15, relative_error=0.05)

        # Create a simple grid and model
        grid = emg3d.TensorMesh(
                [np.ones(32)*250, np.ones(16)*500, np.ones(4)*500],
                np.array([-1250, -1250, -2250]))
        model = emg3d.Model(grid, 1)
        model = emg3d.models.expand_grid_model(model, [1, 0.5], 0)

        # Create a simulation, compute all fields.
        inp = {
            'survey': survey, 'model': model,
            'gridding_opts': {
                'seasurface': 0, 'verb': 1,
                'center_on_edge': (False, True, False),
            },
        }

        b_sim = simulations.Simulation(name='both', gridding='both', **inp)
        f_sim = simulations.Simulation(
            name='freq', gridding='frequency', **inp)
        t_sim = simulations.Simulation(name='src', gridding='source', **inp)
        s_sim = simulations.Simulation(
            name='single', gridding='single', **inp)

        # Quick repr test.
        assert " 24 x 16 (12,288) - 160 x 160 x 96 (2,457," in b_sim.__repr__()
        assert " 24 x 16 (12,288) - 160 x 160 x 96 (2,457," in f_sim.__repr__()
        assert "Source-dependent grids; 64 x 64 x 40 (163," in t_sim.__repr__()
        assert "ources and frequencies; 64 x 64 x 40 (163," in s_sim.__repr__()

        # Quick print_grid test:
        _, _ = capsys.readouterr()  # empty
        b_sim.print_grid_info()
        out, _ = capsys.readouterr()
        assert "= Source: TxED-1; Frequency: 10.0 Hz =" in out
        assert "== GRIDDING IN X ==" in out
        assert b_sim.get_grid('TxED-1', 1.0).__repr__() in out

        _, _ = capsys.readouterr()  # empty
        out = f_sim.print_grid_info(return_info=True)
        out2, _ = capsys.readouterr()
        assert out2 == ""
        assert "= Source: all" in out
        assert "== GRIDDING IN X ==" in out
        assert f_sim.get_grid('TxED-3', 1.0).__repr__() in out

        t_sim.print_grid_info()
        out, _ = capsys.readouterr()
        assert "; Frequency: all" in out
        assert "== GRIDDING IN X ==" in out
        assert t_sim.get_grid('TxED-1', 10.0).__repr__() in out

        _, _ = capsys.readouterr()  # empty
        out = s_sim.print_grid_info(return_info=True)
        out2, _ = capsys.readouterr()
        assert out2 == ""
        assert "= Source: all; Frequency: all =" in out
        assert "== GRIDDING IN X ==" in out
        assert s_sim.get_grid('TxED-3', 0.1).__repr__() in out

        assert s_sim.print_grid_info(verb=-1) is None

        # Grids: Middle source / middle frequency should be the same in all.
        assert f_sim.get_grid('TxED-2', 1.0) == t_sim.get_grid('TxED-2', 1.0)
        assert f_sim.get_grid('TxED-2', 1.0) == s_sim.get_grid('TxED-2', 1.0)
        assert f_sim.get_grid('TxED-2', 1.0) == b_sim.get_grid('TxED-2', 1.0)
        assert f_sim.get_model('TxED-2', 1.0) == t_sim.get_model('TxED-2', 1.0)
        assert f_sim.get_model('TxED-2', 1.0) == s_sim.get_model('TxED-2', 1.0)
        assert f_sim.get_model('TxED-2', 1.0) == b_sim.get_model('TxED-2', 1.0)

        # Copy:
        f_sim_copy = f_sim.copy()
        assert (f_sim.get_grid('TxED-1', 1.0) ==
                f_sim_copy.get_grid('TxED-1', 1.0))
        s_sim_copy = s_sim.copy()
        assert (s_sim.get_grid('TxED-1', 1.0) ==
                s_sim_copy.get_grid('TxED-1', 1.0))
        t_sim_copy = t_sim.copy()
        assert (t_sim.get_grid('TxED-1', 1.0) ==
                t_sim_copy.get_grid('TxED-1', 1.0))

    @pytest.mark.skipif(discretize is None, reason="discretize not installed.")
    def test_print_solver(self, capsys):
        grid = emg3d.TensorMesh(
                h=[[(25, 10, -1.04), (25, 28), (25, 10, 1.04)],
                   [(50, 8, -1.03), (50, 16), (50, 8, 1.03)],
                   [(30, 8, -1.05), (30, 16), (30, 8, 1.05)]],
                origin='CCC')

        model = emg3d.Model(grid, property_x=1.5, property_y=1.8,
                            property_z=3.3, mapping='Resistivity')

        sources = emg3d.TxElectricDipole((0, 0, 0, 0, 0))
        receivers = [emg3d.RxElectricPoint((x, 0, 0, 0, 0))
                     for x in [-10000, 10000]]
        survey = emg3d.Survey(
            name='Test', sources=sources,
            receivers=receivers,
            frequencies=1.0, noise_floor=1e-15, relative_error=0.05,
        )

        inp = {'name': 'Test', 'survey': survey, 'model': model,
               'gridding': 'same'}
        sol = {'sslsolver': False, 'semicoarsening': False,
               'linerelaxation': False, 'maxit': 1}

        # Errors but verb=-1.
        _, _ = capsys.readouterr()  # empty
        simulation = simulations.Simulation(verb=-1, **inp, solver_opts=sol)
        simulation.compute()
        out, _ = capsys.readouterr()
        assert out == ""

        # Errors with verb=0.
        out = simulation.print_solver_info('efield', verb=0, return_info=True)
        assert "= Source TxED-1; Frequency 1.0 Hz = MAX. ITERATION REAC" in out

        # Errors with verb=1.
        _, _ = capsys.readouterr()  # empty
        simulation.print_solver_info('efield', verb=1)
        out, _ = capsys.readouterr()
        assert "= Source TxED-1; Frequency 1.0 Hz = 2.6e-02; 1; 0:00:" in out

        # No errors; solver-verb 3.
        simulation = simulations.Simulation(
                verb=1, **inp, solver_opts={'verb': 3})
        simulation.compute()
        out, _ = capsys.readouterr()
        assert 'MG-cycle' in out
        assert 'CONVERGED' in out

        # No errors; solver-verb 0.
        simulation = simulations.Simulation(
                verb=1, **inp, solver_opts={'verb': 0})
        simulation.compute()
        out, _ = capsys.readouterr()
        assert "= Source TxED-1; Frequency 1.0 Hz = CONVERGED" in out

        # Two sources, only compute 1, assure printing works.
        sources = [emg3d.TxElectricDipole((x, 0, 0, 0, 0)) for x in [0, 10]]
        survey = emg3d.Survey(
            name='Test', sources=sources,
            receivers=receivers,
            frequencies=1.0, noise_floor=1e-15, relative_error=0.05,
        )

        inp = {'name': 'Test', 'survey': survey, 'model': model,
               'gridding': 'same'}
        simulation = simulations.Simulation(**inp, solver_opts={'verb': 0})
        _ = simulation.get_efield('TxED-2', 'f-1')
        simulation.print_solver_info(verb=1)
        out, _ = capsys.readouterr()
        assert "= Source TxED-2; Frequency 1.0 Hz = CONVERGED" in out

    def test_rel_abs_rec(self):
        # Sources
        sources = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.TxElectricDipole, ([0, 100, 200], 0, 0, 0, 0))

        # Abs and rel Receivers
        a_e_rec = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.RxElectricPoint, (1000+np.arange(3)*100, 0, -100, 0, 0))
        r_e_rec = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.RxElectricPoint, (1000, 0, -100, 0, 0), relative=True)
        a_h_rec = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.RxMagneticPoint, (1000+np.arange(3)*100, 0, -100, 0, 0))
        r_h_rec = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.RxMagneticPoint, (1000, 0, -100, 0, 0), relative=True)
        receivers = emg3d.surveys.txrx_lists_to_dict(
                [a_e_rec, r_e_rec, a_h_rec, r_h_rec])

        # Frequencies
        frequencies = (1.0)

        survey = emg3d.Survey(
                sources, receivers, frequencies, name='TestSurv',
                noise_floor=1e-15, relative_error=0.05)

        # Create a simple grid and model
        grid = emg3d.TensorMesh(
                [np.ones(32)*250, np.ones(16)*500, np.ones(16)*500],
                np.array([-1250, -1250, -2250]))
        model = emg3d.Model(grid, 1)

        # Create a simulation, compute all fields.
        simulation = simulations.Simulation(
                survey, model, name='TestSim', max_workers=1,
                solver_opts={'maxit': 1, 'verb': 0, 'plain': True},
                gridding='same')

        simulation.compute()

        # Relative receivers must be same as corresponding absolute receivers
        assert_allclose(
            [simulation.data.synthetic[i, i, 0].data for i in range(3)],
            simulation.data.synthetic[:, 3, 0].data
        )

        assert_allclose(
            [simulation.data.synthetic[i, i+4, 0].data for i in range(3)],
            simulation.data.synthetic[:, 7, 0].data
        )

    def test_tqdm(self):
        inp = {'survey': self.survey, 'model': self.model}

        sim = simulations.Simulation(tqdm_opts=False, **inp)
        assert sim._tqdm_opts['disable']

        sim = simulations.Simulation(tqdm_opts=True, **inp)
        assert not sim._tqdm_opts['disable']
        assert sim._tqdm_opts['bar_format']

        tqdm_opts = {'bar_format': '{bar}'}
        sim = simulations.Simulation(tqdm_opts={'bar_format': '{bar}'}, **inp)
        assert sim._tqdm_opts == tqdm_opts

    def test_select(self):
        sim = self.simulation.select(sources='TxED-1', frequencies='f-2')
        assert sim._gradient is None
        assert sim._misfit is None
        assert list(sim._dict_efield.keys()) == ['TxED-1']
        assert list(sim._dict_efield['TxED-1'].keys()) == ['f-2']


@pytest.mark.skipif(xarray is None, reason="xarray not installed.")
class TestLayeredSimulation():
    if xarray is not None:
        # Create a simple survey

        # Sources: 1 Electric Dipole, 1 Magnetic Dipole.
        s1 = emg3d.TxElectricDipole((0, 1000, -950, 0, 0))
        s2 = emg3d.TxMagneticDipole((0, 3000, -950, 90, 0))
        sources = emg3d.surveys.txrx_lists_to_dict([s1, s2])

        # Receivers: 1 Electric Point, 1 Magnetic Point
        e_rec = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.RxElectricPoint,
                (np.arange(6)*1000, 0, -1000, 0, 0))
        m_rec = emg3d.surveys.txrx_coordinates_to_dict(
                emg3d.RxMagneticPoint,
                (np.arange(6)*1000, 0, -1000, 90, 0))
        receivers = emg3d.surveys.txrx_lists_to_dict([e_rec, m_rec])

        # Frequencies
        frequencies = (1.0, 2.0)

        survey = emg3d.Survey(
                sources, receivers, frequencies, name='TestSurv',
                noise_floor=1e-15, relative_error=0.05)

        # Create a simple grid and model
        grid = emg3d.TensorMesh(
                [np.ones(32)*250, np.ones(16)*500, np.ones(16)*500],
                np.array([-1250, -1250, -2250]))
        model = emg3d.Model(grid, 1)

        # Create a simulation, compute all fields.
        simulation = simulations.Simulation(
            survey, model, name='TestSim', max_workers=1, gridding='single',
            layered=True, layered_opts={'ellipse': {'minor': 0.99}}
        )

        # Compute observed.
        simulation.compute(observed=True, min_offset=1100)
        del simulation.survey.data['synthetic']

    def test_reprs(self):
        test = self.simulation.__repr__()

        assert "Simulation «TestSim»" in test
        assert "Survey «TestSurv»: 2 sources; 12 receivers; 2 frequenc" in test
        assert "Model: resistivity; isotropic; 32 x 16 x 16 (8,192)" in test
        assert "Gridding: layered computation using method 'cylinder'" in test

        test = self.simulation._repr_html_()
        assert "Simulation «TestSim»" in test
        assert "Survey «TestSurv»:    2 sources;    12 receivers;    2" in test
        assert "Model: resistivity; isotropic; 32 x 16 x 16 (8,192)" in test
        assert "Gridding: layered computation using method 'cylinder'" in test

        # Also _info_grids
        txt = ("Gridding: layered computation using method 'cylinder'; "
               "minor: 0.99; radius: 503.29; factor: 1.20")
        assert txt == self.simulation._info_grids

    def test_copy(self, tmpdir):

        sim2 = self.simulation.copy()
        assert self.simulation.layered == sim2.layered
        assert helpers.compare_dicts(self.simulation.layered_opts,
                                     sim2.layered_opts)
        assert sim2.layered_opts['ellipse']['minor'] == 0.99

    def test_layered_opts(self):
        sminp = {'survey': self.survey, 'model': self.model}

        # layered=False: layered_opts just stored as is
        inp = {'ellipse': {'minor': 0.99}}
        simulation = simulations.Simulation(**sminp, layered_opts=inp)
        assert helpers.compare_dicts(simulation.layered_opts, inp)

        # layered=True: layered_opts complete
        simulation.layered = True
        assert simulation.layered_opts['ellipse']['factor'] == 1.2

        # If method not in 'prism'/'cylinder': layered_opts just stored as is
        inp = {'method': 'aoeuaoeu', 'whatever_else': 'yes'}
        sim = simulations.Simulation(**sminp, layered=True, layered_opts=inp)
        assert sim.layered_opts['method'] == 'aoeuaoeu'
        assert sim.layered_opts['whatever_else'] == 'yes'

        # no gridding -> estimate from model
        inp = {'method': 'prism'}
        sim = simulations.Simulation(
                **sminp, gridding='same', layered=True, layered_opts=inp)
        assert sim.layered_opts['method'] == 'prism'
        assert round(sim.layered_opts['ellipse']['radius']) == 503

        # Check defaults for cylinder.
        inp = {'ellipse': {'check_foci': True, 'merge': True}}
        sim = simulations.Simulation(**sminp, layered=True, layered_opts=inp)
        assert sim.layered_opts['method'] == 'cylinder'
        assert round(sim.layered_opts['ellipse']['radius']) == 503
        # Skindepth 1 Hz; 1 Ohm.m
        assert sim.layered_opts['ellipse']['factor'] == 1.2
        assert sim.layered_opts['ellipse']['minor'] == 0.8
        assert sim.layered_opts['ellipse']['merge']

        # Ensure it doesn't change.
        inp = {'mapping': 'Conductivity',
               'properties':  [1/0.3, 1.0, 1.0, 1e-8]}
        inp = {'ellipse': {'factor': 2.0, 'minor': 0.5}}
        sim = simulations.Simulation(**sminp, layered=True, layered_opts=inp)
        assert sim.layered_opts['method'] == 'cylinder'
        assert round(sim.layered_opts['ellipse']['radius']) == 503
        # Skindepth 1 Hz; 1 Ohm.m
        assert sim.layered_opts['ellipse']['factor'] == 2.0
        assert sim.layered_opts['ellipse']['minor'] == 0.5

    def test_print_info(self):
        assert self.simulation.print_solver_info(return_info=True) == ""
        assert self.simulation.print_grid_info(return_info=True) == ""

    def test_not_implemented_things(self):
        with pytest.raises(NotImplementedError, match="for `layered`"):
            self.simulation.jvec('vector')

        with pytest.raises(NotImplementedError, match="No fields if `laye"):
            self.simulation.get_efield('TxED-1', 'f-1')

        # Survey with unsupported electrodes.
        survey = emg3d.Survey(
            sources=emg3d.TxElectricWire([[0, 0, 0], [2, 2, 2]]),
            receivers=emg3d.RxElectricPoint((1000, 500, 100, 0, 0)),
            frequencies=1.0,
        )
        with pytest.raises(ValueError, match='Layered: Only Points and D'):
            simulations.Simulation(survey, self.model, layered=True)

        model = emg3d.Model(self.grid, 1.0, 2.0, 3.0)
        with pytest.raises(NotImplementedError, match='Layered compute not'):
            simulations.Simulation(self.survey, model, layered=True)

    def test_compute_1d(self):

        # Just checking the workflow, not the actual result.
        assert not np.isfinite(self.simulation.data.synthetic.data).sum() > 0
        assert not self.simulation._computed
        self.simulation.compute()
        assert self.simulation._computed
        assert np.isfinite(self.simulation.data.synthetic.data).sum() > 0

        assert self.simulation.misfit > 0.0

        grad = self.simulation.gradient
        assert grad.shape == self.model.shape


@pytest.mark.filterwarnings("ignore:.*lead to deadlocks*:DeprecationWarning")
@pytest.mark.skipif(xarray is None, reason="xarray not installed.")
def test_misfit(tmpdir):
    data = 1
    syn = 5
    rel_err = 0.05
    sources = emg3d.TxElectricDipole((0, 0, 0, 0, 0))
    receivers = emg3d.RxElectricPoint((5, 0, 0, 0, 0))

    survey = emg3d.Survey(
        sources=sources, receivers=receivers, frequencies=100,
        data=np.zeros((1, 1, 1))+data, relative_error=0.05,
    )

    grid = emg3d.TensorMesh([np.ones(10)*2, [2, 2], [2, 2]], (-10, -2, -2))
    model = emg3d.Model(grid, 1)

    simulation = simulations.Simulation(survey=survey, model=model)

    field = emg3d.Field(grid, dtype=np.float64)
    field.field += syn
    simulation._dict_efield['TxED-1']['f-1'] = field
    simulation.data['synthetic'] = simulation.data['observed']*0 + syn

    misfit = 0.5*((syn-data)/(rel_err*data))**2

    def dummy():
        pass

    simulation.compute = dummy  # => switch of compute()

    assert_allclose(simulation.misfit, misfit)
    assert isinstance(simulation.misfit, float)

    # Misfit is a float also after a round trip (JSON failed before).
    for ext in ['json', 'npz'] + (['h5'] if h5py else []):
        fname = os.path.join(tmpdir, f'sim.{ext}')
        simulation.to_file(fname, what='results', verb=0)
        sim2 = simulations.Simulation.from_file(fname, verb=0)
        assert isinstance(sim2.misfit, float)
        assert_allclose(sim2.misfit, misfit)

    # Missing noise_floor / std.
    survey = emg3d.Survey(sources, receivers, 100)
    simulation = simulations.Simulation(
        survey=survey, model=model, gridding_opts={'center_on_edge': True})
    with pytest.raises(ValueError, match="Either `noise_floor` or"):
        simulation.misfit


@pytest.mark.skipif(xarray is None, reason="xarray not installed.")
class TestGradient:

    if xarray is not None:

        # Create a simple mesh.
        hx = np.ones(32)*200
        mesh = emg3d.TensorMesh([hx, hx, hx], origin=[0, 0, 0])

        # Define a simple survey, including 1 el. & 1 magn. receiver
        survey = emg3d.Survey(
            sources=emg3d.TxElectricDipole((1680, 3220, 3210, 20, 5)),
            receivers=[
                emg3d.RxElectricPoint((4751, 3280, 3220, 33, 14)),
                emg3d.RxMagneticPoint((4758, 3230, 3250, 15, 70)),
            ],
            frequencies=1.0,
            relative_error=0.01,
        )

        # Background Model
        con_init = np.ones(mesh.shape_cells)*np.pi

        # Target Model 1: One Block
        con_true = np.ones(mesh.shape_cells)*np.pi
        con_true[13:18, 13:18, 7:13] = 0.001

        # Random mapping
        mapping = rng.choice([
            'Conductivity', 'LgConductivity', 'LnConductivity',
            'Resistivity', 'LgResistivity', 'LnResistivity',
        ])
        k = getattr(emg3d.maps, 'Map'+mapping)()

        model_init = emg3d.Model(mesh, k.forward(con_init), mapping=mapping)
        model_true = emg3d.Model(mesh, k.forward(con_true), mapping=mapping)

        # mesh.plot_3d_slicer(con_true)  # For debug / QC, needs discretize

        sim_inp = {
            'survey': survey,
            'solver_opts': {'plain': True},
            'max_workers': 1,
            'gridding': 'same',
            'verb': 0,
        }

        # Compute data (pre-computed and passed to Survey above)
        sim_data = simulations.Simulation(model=model_true, **sim_inp)
        sim_data.compute(observed=True)
        del sim_inp['survey'].data['synthetic']

    def test_errors(self):
        mesh = emg3d.TensorMesh([[2, 2], [2, 2], [2, 2]], origin=(-1, -1, -1))
        survey = emg3d.Survey(
            sources=emg3d.TxElectricDipole((-1.5, 0, 0, 0, 0)),
            receivers=emg3d.RxElectricPoint((1.5, 0, 0, 0, 0)),
            frequencies=1.0,
            relative_error=0.01,
        )
        sim_inp = {'survey': survey, 'gridding': 'same'}

        # Dummy misfit, so it doesn't want to compute it.
        misfit = np.sum(self.survey.data.observed)

        # Model with electric permittivity.
        simulation = simulations.Simulation(
                model=emg3d.Model(mesh, epsilon_r=3), **sim_inp)
        simulation._misfit = misfit
        with pytest.raises(NotImplementedError, match='for el. permittivity'):
            simulation.gradient

        # Model with magnetic permeability.
        simulation = simulations.Simulation(
                model=emg3d.Model(mesh, mu_r=np.ones(mesh.shape_cells)*np.pi),
                **sim_inp)
        simulation._misfit = misfit
        with pytest.raises(NotImplementedError, match='for magn. permeabili'):
            simulation.gradient

    def test_as_vs_fd_gradient(self, capsys):

        # Compute adjoint state misfit and gradient
        sim = simulations.Simulation(model=self.model_init, **self.sim_inp)
        data_misfit = sim.misfit
        grad = sim.gradient

        # For Debug / QC, needs discretize
        # from matplotlib.colors import LogNorm, SymLogNorm
        # mesh.plot_3d_slicer(
        #         grad.ravel('F'),
        #         pcolor_opts={
        #             'cmap': 'RdBu_r',
        #             'norm': SymLogNorm(linthresh=1e-2, base=10,
        #                                vmin=-1e1, vmax=1e1)}
        #         )

        # We test a random cell. The NRMSD should be way below 1 %. However,
        # - close to the boundary,
        # - in regions where the gradient is almost zero,
        # - in regions where the gradient changes sign, and
        # - close to the source,
        # the NRMSD can become large. This is mainly due to numerics and our
        # coarse mesh (MAIN REASON; used for speed). We limit therefore the
        # "randomness" to cells where the gradient (resp. its
        # "conductivity-equivalent") is bigger than 3.0 (gradient varies
        # roughly from -70 to +70), exclude cells close to the source, and only
        # assure that the NRMSD is less than 1.5 %.

        # The mapping is random, but for the limitation check, we use the
        # conductivity equivalent by undoing map.derivative_chain().
        cgrad = grad.copy()
        if self.mapping == 'Resistivity':
            cgrad /= -self.con_init**2
        elif self.mapping == 'LgResistivity':
            cgrad /= -self.con_init*np.log(10)
        elif self.mapping == 'LnResistivity':
            cgrad /= -self.con_init
        elif self.mapping == 'LgConductivity':
            cgrad /= self.con_init*np.log(10)
        elif self.mapping == 'LnConductivity':
            cgrad /= self.con_init

        # Exclude cells around the source.
        cgrad[5:12, 12:20, 12:20] = 0.0

        # Get possible indices and select a random set.
        indices = np.argwhere(abs(cgrad) > 3.0)
        ix, iy, iz = indices[np.random.randint(indices.shape[0])]

        # Compute NRMSD.
        nrmsd = alternatives.fd_vs_as_gradient(
                (ix, iy, iz), self.model_init, grad, data_misfit, self.sim_inp)

        assert nrmsd < 1.5

    @pytest.mark.skipif(discretize is None, reason="discretize not installed.")
    @pytest.mark.skipif(h5py is None, reason="h5py not installed.")
    def test_adjoint(self, tmpdir):

        sim = simulations.Simulation(
                model=self.model_init, file_dir=str(tmpdir), **self.sim_inp)

        discretize.tests.assert_isadjoint(
            lambda u: sim.jvec(u).real,  # Because jtvec returns .real
            sim.jtvec,
            self.mesh.shape_cells,
            self.survey.shape,
            random_seed=rng,
        )

        sim = simulations.Simulation(
                model=self.model_init, file_dir=str(tmpdir),
                **{**self.sim_inp, 'gridding': 'both',
                   'gridding_opts': {'vector': 'xyz'}}
        )

        discretize.tests.assert_isadjoint(
            lambda u: sim.jvec(u).real,  # Because jtvec returns .real
            sim.jtvec,
            self.mesh.shape_cells,
            self.survey.shape,
            random_seed=rng,
        )

    @pytest.mark.skipif(discretize is None, reason="discretize not installed.")
    @pytest.mark.skipif(h5py is None, reason="h5py not installed.")
    def test_adjoint_hti(self):

        model_init = emg3d.Model(
            self.mesh,
            self.k.forward(self.con_init),
            property_y=self.k.forward(1.1*self.con_init),
            mapping=self.mapping
        )

        sim = simulations.Simulation(model=model_init, **self.sim_inp)

        discretize.tests.assert_isadjoint(
            lambda u: sim.jvec(u).real,
            sim.jtvec,
            (2, *self.mesh.shape_cells),
            self.survey.shape,
            random_seed=rng,
        )

    @pytest.mark.skipif(discretize is None, reason="discretize not installed.")
    @pytest.mark.skipif(h5py is None, reason="h5py not installed.")
    def test_adjoint_vti(self):

        model_init = emg3d.Model(
            self.mesh,
            self.k.forward(self.con_init),
            property_z=self.k.forward(1.4*self.con_init),
            mapping=self.mapping
        )

        sim = simulations.Simulation(model=model_init, **self.sim_inp)

        discretize.tests.assert_isadjoint(
            lambda u: sim.jvec(u).real,
            sim.jtvec,
            (2, *self.mesh.shape_cells),
            self.survey.shape,
            random_seed=rng,
        )

    @pytest.mark.skipif(discretize is None, reason="discretize not installed.")
    @pytest.mark.skipif(h5py is None, reason="h5py not installed.")
    def test_adjoint_triaxial(self):

        model_init = emg3d.Model(
            self.mesh,
            self.k.forward(self.con_init),
            property_y=self.k.forward(1.1*self.con_init),
            property_z=self.k.forward(1.4*self.con_init),
            mapping=self.mapping
        )

        sim = simulations.Simulation(model=model_init, **self.sim_inp)

        discretize.tests.assert_isadjoint(
            lambda u: sim.jvec(u).real,
            sim.jtvec,
            (3, *self.mesh.shape_cells),
            self.survey.shape,
            random_seed=rng,
        )

    @pytest.mark.skipif(discretize is None, reason="discretize not installed.")
    @pytest.mark.skipif(h5py is None, reason="h5py not installed.")
    def test_misfit(self, tmpdir):

        sim = simulations.Simulation(
                model=self.model_init, file_dir=str(tmpdir), **self.sim_inp)
        m0 = 2*sim.model.property_x

        def func2(x):
            sim.model.property_x[...] = m0
            return sim.jvec(x.reshape(sim.model.shape, order='F'))

        def func1(x):
            sim.model.property_x[...] = x.reshape(sim.model.shape)
            sim.clean('computed')

            # Quick test that clean() removes the files
            assert len(os.listdir(tmpdir)) == 0

            sim.compute()
            return sim.data.synthetic.data, func2

        assert discretize.tests.check_derivative(
            func1, m0, plotIt=False, num=3, random_seed=rng,
        )

    @pytest.mark.skipif(h5py is None, reason="h5py not installed.")
    def test_jtvec_gradient(self):
        # Gradient is the same as jtvec(residual*weights).
        sim = simulations.Simulation(model=self.model_init, **self.sim_inp)
        g = sim.gradient
        j = sim.jtvec(vector=sim.survey.data.residual*sim.survey.data.weights)
        assert_allclose(g, j)

    @pytest.mark.skipif(h5py is None, reason="h5py not installed.")
    def test_tol_gradient(self, capsys):
        sim = simulations.Simulation(model=self.model_init, **self.sim_inp)
        assert sim.tol_forward == 1e-6
        assert sim.tol_gradient == 1e-6
        sim_inp = self.sim_inp.copy()
        sim_inp['solver_opts']['tol'] = 1e-2
        sim_inp['solver_opts']['tol_gradient'] = 1e-1
        sim = simulations.Simulation(model=self.model_init, **sim_inp)
        assert sim.tol_forward == 1e-2
        assert sim.tol_gradient == 1e-1
        simdict = sim.to_dict()
        sim2 = simulations.Simulation.from_dict(simdict)
        assert sim.tol_forward == 1e-2
        assert sim.tol_gradient == 1e-1
        sim2.solver_opts['verb'] = 3
        sim2.solver_opts['log'] = 1
        _, _ = capsys.readouterr()  # empty
        sim2.compute()
        out, _ = capsys.readouterr()
        assert "tol       : 0.01" in out
        sim2.gradient
        out, _ = capsys.readouterr()
        assert "tol       : 0.1" in out
        sim2.jvec(sim.model.property_x)
        out, _ = capsys.readouterr()
        assert "tol       : 0.1" in out


@pytest.mark.skipif(xarray is None, reason="xarray not installed.")
@pytest.mark.parametrize('mapping, gridding, case', [
    *[(m, g, 'isotropic') for m in ['Conductivity', 'LgResistivity']
      for g in ['single', 'frequency', 'both']],
    ('Conductivity', 'single', 'HTI'),
    ('LgResistivity', 'frequency', 'VTI'),
    ('Conductivity', 'both', 'triaxial'),
])
def test_jvec_jtvec_vs_fd_interpolated_model(mapping, gridding, case):
    # If the computational grid differs from the model grid, the model is
    # interpolated with log-volume averaging (geometric mean). jvec and jtvec
    # must be consistent with that (not with a linear average). A homogeneous
    # model cannot detect this, so we use a heterogeneous model with an air
    # layer, and compare against central finite differences.
    # With gridding='frequency' (two frequencies) or 'both' (two sources and
    # two frequencies), there are several different computational grids,
    # whose contributions are summed. The anisotropic cases (HTI, VTI,
    # triaxial) have independent random properties per direction.
    hx = np.ones(16)*500.0
    hz = np.r_[np.ones(2)*800.0, np.ones(12)*200.0, np.ones(2)*800.0]
    grid = emg3d.TensorMesh([hx, hx, hz], origin=(-4000, -4000, -2800))

    rng = np.random.default_rng(1)
    cz = grid.cell_centers_z[None, None, :]
    earth = np.broadcast_to(cz < 0, grid.shape_cells)
    keys = {'isotropic': 'x', 'HTI': 'xy', 'VTI': 'xz',
            'triaxial': 'xyz'}[case]
    con = np.where(cz > 0, 1e-8, np.where(cz > -600, 1/30, 1/5))
    con = np.array([
        np.where(earth, con*np.exp(0.5*rng.normal(size=grid.shape_cells)),
                 con) for _ in keys])
    mapobj = getattr(emg3d.maps, 'Map'+mapping)()
    m0 = mapobj.forward(con)

    # Perturbation (only in the earth), relative for linear mappings.
    dm = np.array([np.where(earth, rng.normal(size=grid.shape_cells), 0.0)
                   for _ in keys])
    if mapping == 'Conductivity':
        dm *= m0

    sources = [emg3d.TxElectricDipole((x, 0, -50, 0, 0), length=100.0)
               for x in ([0, -500] if gridding == 'both' else [0])]
    survey = emg3d.Survey(
        sources=sources,
        receivers=[emg3d.RxElectricPoint((x, 0, -10, y, 0))
                   for y in (0, 90) for x in (1000, 2000)],
        frequencies=1.0 if gridding == 'single' else [1.0, 10.0],
        noise_floor=1.0,
    )

    # Explicit gridding properties and cell widths; otherwise they are taken
    # from the model, and the air yields cells of several hundred kilometres.
    # Minimum widths are about 900 m (1 Hz) and 400 m (10 Hz), so the
    # computational grids are small, realistic, and differ per frequency.
    # Grids are centered on the source for 'both', else at the origin.
    gopts = {'center_on_edge': True,
             'mapping': 'Conductivity',
             'properties': [1/30, 1/5, 1/5, 1/5, 1/5, 1/5, 1/5],
             'min_width_limits': (400, 1000),
             'domain': ([-2000, 3000], [-1500, 1500], [-1500, 100])}
    if gridding != 'both':
        gopts['center'] = (0, 0, 0)

    def sim(m):
        return simulations.Simulation(
            survey=survey.copy(),
            model=emg3d.Model(grid, mapping=mapping, **{
                f'property_{k}': mk for k, mk in zip(keys, m)}),
            gridding=gridding,
            gridding_opts=gopts,
            solver_opts={'tol': 1e-10, 'plain': True},
            max_workers=1, verb=0, tqdm_opts=False,
        )

    simulation = sim(m0)
    simulation.compute()
    assert simulation.model.case == case
    grids = [simulation.get_grid(*sf) for sf in simulation._srcfreq]
    assert all(simulation.model.grid != g for g in grids)
    assert len(grids) == {'single': 1, 'frequency': 2, 'both': 4}[gridding]
    for i, g in enumerate(grids):  # All computational grids differ.
        assert all(g != g2 for g2 in grids[i+1:])

    # Central finite differences of J dm.
    h = 1e-3
    sp, sm = sim(m0 + h*dm), sim(m0 - h*dm)
    sp.compute()
    sm.compute()
    fd = (sp.data.synthetic.data - sm.data.synthetic.data)/(2*h)

    # Errors are below 2e-6 with log-averaging, but were 2e-2 to 4e3 with the
    # adjoint of the linear averaging (emg3d v1.9.1).

    # jvec.
    jv = simulation.jvec(dm)
    assert np.linalg.norm(jv - fd)/np.linalg.norm(fd) < 1e-5

    # jtvec: dot-product test against finite differences.
    v = rng.normal(size=fd.shape) + 1j*rng.normal(size=fd.shape)
    jt = simulation.jtvec(v)
    assert_allclose(np.sum(jt*dm), np.real(np.vdot(v, fd)), rtol=1e-5)


@pytest.mark.skipif(xarray is None, reason="xarray not installed.")
@pytest.mark.parametrize('interpolation', ['linear', 'cubic'])
def test_jvec_jtvec_vs_fd_receiver_interpolation(interpolation):
    # jvec and jtvec against central finite differences for electric and
    # magnetic receivers (rotated), for linear and cubic receiver
    # interpolation, in the frequency and in the Laplace domain. With cubic,
    # emg3d v1.9.1 used the adjoint of the linear interpolation in jtvec,
    # which gave errors of O(1e-3) to O(1e-1). In the Laplace domain, jvec
    # was wrong and jtvec failed up to emg3d v1.9.1.
    hx = np.r_[400, 300, 200*np.ones(12), 300, 400]
    hz = np.r_[400, 200*np.ones(14), 400]
    grid = emg3d.TensorMesh([hx, hx, hz], origin=(-1900, -1900, -2600))
    m0 = np.ones(grid.shape_cells)
    m0[:, :, -4:] = 1e-8                   # Air.
    m0[4:12, 4:10, 7:11] = 0.7             # Heterogeneity.
    m0[5:8, 5:9, 8:10] = 0.1
    dm = np.random.default_rng(42).uniform(0.5, 1.5, grid.shape_cells)*m0*0.3
    dm[:, :, -4:] = 0

    receivers = {}
    for i, x in enumerate([-500, -150, 230, 610]):
        receivers[f'E{i}'] = emg3d.RxElectricPoint((x, 77, -40, 10*i, -5*i))
        receivers[f'H{i}'] = emg3d.RxMagneticPoint(
                (x, -63, -40, 90-10*i, 7*i))
    survey = emg3d.Survey(
        sources=emg3d.TxElectricDipole((-900, 0, -150, 20, 0), length=100.0),
        receivers=receivers, frequencies={'f': 1.0, 's': -1.0},
        noise_floor=1.0,
    )

    def sim(m):
        return simulations.Simulation(
            survey=survey.copy(),
            model=emg3d.Model(grid, m, mapping='Conductivity'),
            gridding='same',
            receiver_interpolation=interpolation,
            solver_opts={'tol': 1e-10, 'plain': True},
            max_workers=1, verb=0, tqdm_opts=False,
        )
    simulation = sim(m0)
    simulation.compute()

    # Central FD (h=1e-3).
    h = 1e-3
    sim_p, sim_m = sim(m0 + h*dm), sim(m0 - h*dm)
    sim_p.compute()
    sim_m.compute()
    fd = (sim_p.data.synthetic.data - sim_m.data.synthetic.data)/(2*h)

    # jvec.
    jv = simulation.jvec(dm)
    assert np.linalg.norm(jv - fd)/np.linalg.norm(fd) < 1e-5

    # jtvec: dot-product test with a random complex data vector,
    # <J^T v, dm> = Re<v, J dm>.
    rng_v = np.random.default_rng(7)
    v = rng_v.standard_normal(fd.shape) + 1j*rng_v.standard_normal(fd.shape)
    jt = simulation.jtvec(v)
    assert_allclose(np.sum(jt*dm), np.real(np.vdot(v, fd)), rtol=1e-5)


@pytest.mark.skipif(xarray is None, reason="xarray not installed.")
@pytest.mark.parametrize('interpolation', ['linear', 'cubic'])
def test_jtvec_receiver_outside(interpolation):
    # A receiver outside the grid has NaN synthetic data; jtvec must ignore
    # it also if the provided vector is finite there (finite weights).
    grid = emg3d.TensorMesh([np.ones(16)*50]*3, origin=(-400, -400, -400))
    receivers = {'in': emg3d.RxElectricPoint((150, 30, -50, 20, 10)),
                 'out': emg3d.RxElectricPoint((5000, 30, -50, 20, 10))}
    survey = emg3d.Survey(
        emg3d.TxElectricDipole((-100, 0, 0, 10, 5)), receivers,
        frequencies=1.0, noise_floor=1e-15,
    )
    sim = simulations.Simulation(
        survey, emg3d.Model(grid, 1.0), gridding='same',
        receiver_interpolation=interpolation, max_workers=1, verb=0,
        tqdm_opts=False,
    )
    sim.compute()
    assert np.isnan(sim.data.synthetic.data[0, 1, 0])
    sim.data.observed[...] = sim.data.synthetic.data*1.1
    sim.misfit

    v = np.ones(sim.survey.shape, dtype=complex)
    g_all = sim.jtvec(v)
    v[:, 1, :] = 0
    assert_allclose(g_all, sim.jtvec(v), rtol=0, atol=0)


def test_all_dir():
    assert set(simulations.__all__) == set(dir(simulations))
