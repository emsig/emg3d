import pytest
import numpy as np
from scipy import constants
from os.path import join, dirname
from numpy.testing import assert_allclose

import emg3d
from emg3d import fields

from . import alternatives, helpers


try:
    import discretize
except ImportError:
    discretize = None

# Data generated with tests/create_data/regression.py
REGRES = emg3d.load(join(dirname(__file__), 'data', 'regression.npz'))


class TestField:
    grid = emg3d.TensorMesh([[.5, 8], [1, 4], [2, 8]], (0, 0, 0))

    ex = helpers.dummy_field(*grid.shape_edges_x, imag=True)
    ey = helpers.dummy_field(*grid.shape_edges_y, imag=True)
    ez = helpers.dummy_field(*grid.shape_edges_z, imag=True)

    # Test the views
    field = np.r_[ex.ravel('F'), ey.ravel('F'), ez.ravel('F')]

    def test_basic(self):
        ee = fields.Field(self.grid, self.field)
        assert_allclose(ee.field, self.field)
        assert_allclose(ee.fx, self.ex)
        assert_allclose(ee.fy, self.ey)
        assert_allclose(ee.fz, self.ez)
        assert ee.smu0 is None
        assert ee.sval is None
        assert ee.frequency is None
        assert ee.electric
        assert ee.field.dtype == self.field.dtype
        assert ee == ee.interpolate_to_grid(ee.grid)

        # Check representation of Field.
        assert f"Field: electric; {ee.grid.shape_cells[0]} x" in ee.__repr__()

        # Test amplitude and phase.

        assert_allclose(ee.fx.amp(), np.abs(ee.fx))
        assert_allclose(ee.fy.pha(unwrap=False), np.angle(ee.fy))

        # Test the other possibilities to initiate a Field-instance.
        frequency = 1.0
        ee3 = fields.Field(self.grid, frequency=frequency,
                           dtype=self.field.dtype)
        assert ee.field.size == ee3.field.size
        assert ee.field.dtype == np.complex128
        assert ee3.frequency == frequency

        # Try setting values
        ee3.field = ee.field
        assert_allclose(ee3.smu0/ee3.sval, constants.mu_0)
        assert ee != ee3  # First has no frequency
        ee3.fx = ee.fx
        ee3.fy = ee.fy
        ee3.fz = ee.fz

        # Negative
        ee4 = fields.Field(self.grid, frequency=-frequency)
        assert ee.field.size == ee4.field.size
        assert ee4.field.dtype == np.float64
        assert ee4.frequency == frequency
        assert ee4._frequency == -frequency
        assert ee4.smu0/ee4.sval == constants.mu_0

    def test_dtype(self):
        with pytest.raises(ValueError, match="must be f>0"):
            _ = fields.Field(self.grid, frequency=0.0)

        with pytest.warns(np.exceptions.ComplexWarning, match="Casting compl"):
            lp = fields.Field(self.grid, self.field, frequency=-1)
        assert lp.field.dtype == np.float64

        ignore = fields.Field(self.grid, frequency=-1, dtype=np.int64)
        assert ignore.field.dtype == np.float64

        ignore = fields.Field(self.grid, self.field, dtype=np.int64)
        assert ignore.field.dtype == np.complex128

        respected = fields.Field(self.grid, dtype=np.int64)
        assert respected.field.dtype == np.int64

        default = fields.Field(self.grid)
        assert default.field.dtype == np.complex128

    def test_copy_dict(self, tmpdir):
        ee = fields.Field(self.grid, self.field)
        # Test copy
        e2 = ee.copy()
        assert ee == e2
        assert_allclose(ee.fx, e2.fx)
        assert_allclose(ee.fy, e2.fy)
        assert_allclose(ee.fz, e2.fz)
        assert not np.may_share_memory(ee.field, e2.field)

        edict = ee.to_dict()
        del edict['grid']
        with pytest.raises(KeyError, match="'grid'"):
            fields.Field.from_dict(edict)

    def test_interpolate_to_grid(self):
        # We only check here that it gives the same as calling the function
        # itself; the rest should be tested in interpolate().
        grid1 = emg3d.TensorMesh(
                [np.ones(8), np.ones(8), np.ones(8)], (0, 0, 0))
        grid2 = emg3d.TensorMesh([[2, 2, 2, 2], [3, 3], [4, 4]], (0, 0, 0))
        ee = fields.Field(grid1)
        ee.field = np.ones(ee.field.size) + 2j*np.ones(ee.field.size)
        e2 = ee.interpolate_to_grid(grid2)
        assert_allclose(e2.field, 1+2j)

    def test_get_receiver(self):
        # We only check here that it gives the same as calling the function
        # itself; the rest should be tested in get_receiver().
        grid1 = emg3d.TensorMesh(
                [np.ones(8), np.ones(8), np.ones(8)], (0, 0, 0))
        ee = fields.Field(grid1)
        ee.field = np.arange(ee.field.size) + 2j*np.arange(ee.field.size)
        resp = ee.get_receiver((4, 4, 4, 0, 0))
        assert_allclose(resp, 323.5 + 647.0j)

    def test_magnetic(self):
        ee = fields.Field(self.grid, electric=False)
        assert not ee.electric
        assert ee.fx.shape == self.grid.shape_faces_x
        assert ee.fy.shape == self.grid.shape_faces_y
        assert ee.fz.shape == self.grid.shape_faces_z
        assert ee.smu0 is None
        assert ee.sval is None
        assert ee.frequency is None

        # Check representation of Field.
        assert f"Field: magnetic; {ee.grid.shape_cells[0]} x" in ee.__repr__()

        # Try setting values
        ee.field = np.arange(self.grid.n_faces)
        ee.fx = np.ones(self.grid.shape_faces_x)
        ee.fy = np.ones(self.grid.shape_faces_y)
        ee.fz = np.ones(self.grid.shape_faces_z)


class TestGetSourceField:
    def test_basic(self, capsys):
        src = [100, 200, 300, 27, 31]
        h = np.ones(4)
        grid = emg3d.TensorMesh([h*200, h*400, h*800], (-450, -850, -1650))
        freq = 1.2458

        vfield = fields.get_source_field(grid, src, None)
        sfield = fields.get_source_field(grid, src, freq, strength=1)
        iomegamu = 2j*np.pi*freq*constants.mu_0

        assert_allclose(vfield.field, sfield.field/-iomegamu)

        # Check number of edges
        assert 4 == sfield.fx[sfield.fx != 0].size
        assert 4 == sfield.fy[sfield.fy != 0].size
        assert 4 == sfield.fz[sfield.fz != 0].size

        # Check source cells
        h = np.cos(np.deg2rad(src[4]))
        y = np.sin(np.deg2rad(src[3]))*h
        x = np.cos(np.deg2rad(src[3]))*h
        z = np.sin(np.deg2rad(src[4]))
        assert_allclose(np.sum(vfield.fx/x), 1)
        assert_allclose(np.sum(vfield.fy/y), 1)
        assert_allclose(np.sum(vfield.fz/z), 1)
        assert sfield._frequency == freq
        assert sfield.frequency == freq
        assert_allclose(sfield.smu0, iomegamu)

        # Put source on final node, should still work.
        src = [grid.nodes_x[0], grid.nodes_x[0]+1,
               grid.nodes_y[-1]-1, grid.nodes_y[-1],
               grid.nodes_z[0], grid.nodes_z[0]+1]
        sfield = fields.get_source_field(grid, src, freq, strength=1.0)
        tot_field = np.linalg.norm(
                [np.sum(sfield.fx), np.sum(sfield.fy), np.sum(sfield.fz)])
        assert_allclose(tot_field/np.abs(np.sum(iomegamu)), np.sqrt(3))

        out, _ = capsys.readouterr()  # Empty capsys

        # Same for Laplace domain
        src = [100, 200, 300, 27, 31]
        h = np.ones(4)
        grid = emg3d.TensorMesh([h*200, h*400, h*800], (-450, -850, -1650))
        freq = 1.2458
        sfield = fields.get_source_field(grid, src, -freq)
        smu = freq*constants.mu_0

        # Check number of edges
        assert 4 == sfield.fx[sfield.fx != 0].size
        assert 4 == sfield.fy[sfield.fy != 0].size
        assert 4 == sfield.fz[sfield.fz != 0].size

        # Check source cells
        h = np.cos(np.deg2rad(src[4]))
        y = np.sin(np.deg2rad(src[3]))*h
        x = np.cos(np.deg2rad(src[3]))*h
        z = np.sin(np.deg2rad(src[4]))
        assert_allclose(np.sum(sfield.fx/x/smu), -1)
        assert_allclose(np.sum(sfield.fy/y/smu), -1)
        assert_allclose(np.sum(sfield.fz/z/smu), -1)
        assert sfield._frequency == -freq
        assert sfield.frequency == freq
        assert_allclose(sfield.smu0, freq*constants.mu_0)

    def test_point_vs_finite(self, capsys):

        # 1a. Source within one cell, normalized.
        h = np.ones(3)*500
        grid1 = emg3d.TensorMesh([h, h, h], np.array([-750, -750, -750]))
        d_src = (0, 0., 0., 23, 15)
        f_src = emg3d.electrodes.point_to_dipole(d_src, 1.0)
        dsf = fields.get_source_field(grid1, d_src, 1)
        fsf = fields.get_source_field(grid1, f_src, 1)
        assert fsf == dsf

        # 1b. Source within one cell, source strength = pi.
        d_src = (0, 0., 0., 32, 53)
        f_src = emg3d.electrodes.point_to_dipole(d_src, 1.0)
        dsf = fields.get_source_field(grid1, d_src, 3.3, strength=np.pi)
        fsf = fields.get_source_field(grid1, f_src, 3.3, strength=np.pi)
        assert fsf == dsf

        # 1c. Source over various cells.
        h = np.ones(8)*200
        grid2 = emg3d.TensorMesh([h, h, h], np.array([-800, -800, -800]))
        d_src = (0, 0., 0., 40, 20)
        length = 300.0
        f_src = emg3d.electrodes.point_to_dipole(d_src, length)
        dsf = fields.get_source_field(grid2, d_src, 10.0, strength=1.0)
        fsf = fields.get_source_field(grid2, f_src, 10.0, strength=1.0)
        assert_allclose(fsf.fx.sum()/length, dsf.fx.sum())
        assert_allclose(fsf.fy.sum()/length, dsf.fy.sum())
        assert_allclose(fsf.fz.sum()/length, dsf.fz.sum())

        # 1d. Source over various cells, source strength = pi.
        slen = 300
        strength = np.pi
        d_src = (0, 0., 0., 20, 30)
        f_src = emg3d.electrodes.point_to_dipole(d_src, slen)
        dsf = fields.get_source_field(
                grid2, d_src, 1.3, strength=slen*strength)
        fsf = fields.get_source_field(grid2, f_src, 1.3, strength=strength)
        assert_allclose(fsf.fx.sum(), dsf.fx.sum())
        assert_allclose(fsf.fy.sum(), dsf.fy.sum())
        assert_allclose(fsf.fz.sum(), dsf.fz.sum())

        # 1e. Source over various stretched cells, source strength = pi.
        h1 = helpers.widths(4, 2, 200, 1.1)
        h2 = helpers.widths(4, 2, 200, 1.2)
        h3 = helpers.widths(4, 2, 200, 1.2)
        origin = np.array([-h1.sum()/2, -h2.sum()/2, -h3.sum()/2])
        grid3 = emg3d.TensorMesh([h1, h2, h3], origin)
        slen = 333
        strength = np.pi
        d_src = (0, 0., 0., 50, 33)
        f_src = emg3d.electrodes.point_to_dipole(d_src, slen)
        dsf = fields.get_source_field(
                grid3, d_src, 0.7, strength=slen*strength)
        fsf = fields.get_source_field(grid3, f_src, 0.7, strength=strength)
        assert_allclose(fsf.fx.sum(), dsf.fx.sum())
        assert_allclose(fsf.fy.sum(), dsf.fy.sum())
        assert_allclose(fsf.fz.sum(), dsf.fz.sum())

    def test_arbitrarily_shaped_source(self):
        h = np.ones(4)
        grid = emg3d.TensorMesh([h*200, h*400, h*800], [-400, -800, -1600])
        freq = 1.11
        strength = np.pi
        src = (0, 0, 0, 0, 90)

        # Manually
        sman = fields.Field(grid, frequency=freq)
        src4xxyyzz = [
            np.r_[src[0]-0.5, src[0]+0.5, src[1]-0.5,
                  src[1]-0.5, src[2], src[2]],
            np.r_[src[0]+0.5, src[0]+0.5, src[1]-0.5,
                  src[1]+0.5, src[2], src[2]],
            np.r_[src[0]+0.5, src[0]-0.5, src[1]+0.5,
                  src[1]+0.5, src[2], src[2]],
        ]
        for srcl in src4xxyyzz:
            sman.field += fields.get_source_field(
                    grid, srcl, freq, strength=strength).field

        # Computed
        src5xyz = np.array(
            [[src[0]-0.5, src[0]+0.5, src[0]+0.5, src[0]-0.5],
             [src[1]-0.5, src[1]-0.5, src[1]+0.5, src[1]+0.5],
             [src[2], src[2], src[2], src[2]]]
        ).T
        scomp = fields.get_source_field(grid, src5xyz, freq, strength=strength)
        assert_allclose(sman.field, scomp.field)

        # Normalized
        sman = fields.Field(grid, frequency=freq)
        for srcl in src4xxyyzz:
            sman.field += fields.get_source_field(
                    grid, srcl, freq, strength=1/3).field
        scomp = fields.get_source_field(grid, src5xyz, freq, strength=1/3)
        assert_allclose(sman.field, scomp.field)

    def test_all_alternatives(self):
        h = np.ones(20)*20
        grid = emg3d.TensorMesh([h, h, h], (-200, -200, -200))
        frequency = 0.765
        strength = 15

        # # (5, ) # #
        src_tuple = (5, 7, 9.5, 23, 65)
        length = 1.23
        # electric  TxElectricDipole
        src_e = emg3d.electrodes.TxElectricDipole(
                src_tuple, length=length, strength=strength)
        f1 = fields.get_source_field(grid, src_e, frequency=frequency)
        f2 = fields.get_source_field(grid, src_tuple, frequency=frequency,
                                     strength=strength, length=length)
        assert f1 == f2
        # magnetic  TxMagneticDipole
        src_m = emg3d.electrodes.TxMagneticDipole(src_tuple, strength=strength)
        f3 = fields.get_source_field(grid, src_m, frequency=frequency)
        f4 = fields.get_source_field(grid, src_tuple, frequency=frequency,
                                     strength=strength, electric=False)
        assert f3 == f4

        # # (6, ) # #
        src_tuple = [-10, 0, 50, 55, -30, 20]
        # electric  TxElectricDipole
        src_e = emg3d.electrodes.TxElectricDipole(src_tuple)
        f1 = fields.get_source_field(grid, src_e, frequency=frequency)
        f2 = fields.get_source_field(grid, src_tuple, frequency=frequency)
        assert f1 == f2
        # magnetic  TxMagneticDipole
        src_m = emg3d.electrodes.TxMagneticDipole(
                src_tuple, strength=strength)
        f3 = fields.get_source_field(grid, src_m, frequency=frequency)
        f4 = fields.get_source_field(grid, src_tuple, frequency=frequency,
                                     strength=strength, electric=False)
        assert f3 == f4

        # # (2, 3) # #  TxElectricWire
        src_tuple = np.array([[-5, -5, -5], [0, 0, 0], [44, 44, 44]])
        # electric TxElectricWire
        src_e = emg3d.electrodes.TxElectricWire(
                src_tuple, strength=strength)
        f1 = fields.get_source_field(grid, src_e, frequency=frequency)
        f2 = fields.get_source_field(grid, src_tuple, frequency=frequency,
                                     strength=strength)
        assert f1 == f2

        # TxElectricPoint
        h = [2, 1, 1, 2]
        grid = emg3d.TensorMesh([h, h, h], (-3, -3, -3))
        vfield = fields._point_vector(grid, (0, 0, 0, 0, 0))
        src = emg3d.electrodes.TxElectricPoint((0, 0, 0, 0, 0))
        sfield = fields.get_source_field(grid, src, frequency=None)
        assert_allclose(sfield.field, vfield.field)

    def test_all_alternatives_mag(self):
        h = np.ones(20)*20
        grid = emg3d.TensorMesh([h, h, h], (-200, -200, -200))
        h = [2, 1, 1, 2]
        grid = emg3d.TensorMesh([h, h, h], (-3, -3, -3))
        vfield = fields._point_vector_magnetic(grid, (0, 0, 0, 0, 0), None)
        src = emg3d.electrodes.TxMagneticPoint((0, 0, 0, 0, 0))
        sfield = fields.get_source_field(grid, src, frequency=None)
        assert_allclose(sfield.field, vfield.field)


class TestGetReceiver:
    def test_runs_warnings(self):
        # The interpolation happens in maps.interp_spline_3d.
        # Here we just check the 'other' things: warning and errors, and that
        # it is composed correctly.

        # Check cubic spline runs fine (NOT CHECKING ACTUAL VALUES!.
        grid = emg3d.TensorMesh(
                [np.ones(4), np.array([1, 2, 3, 1]), np.array([2, 1, 1, 1])],
                [0, 0, 0])
        field = fields.Field(grid)
        field.field = np.ones(field.field.size) + 1j*np.ones(field.field.size)

        grid = emg3d.TensorMesh(
                [np.ones(6), np.array([1, 1, 2, 3, 1]),
                 np.array([1, 2, 1, 1, 1])], [-1, -1, -1])
        efield = fields.Field(grid, frequency=1)
        n = efield.field.size
        efield.field = np.ones(n) + 1j*np.ones(n)

        # Provide wrong rec_loc input:
        with pytest.raises(ValueError, match='`receiver` needs to be in the'):
            fields.get_receiver(efield, (1, 1, 1))

    def test_basics(self):

        # Coarse check with emg3d.solve and empymod.
        x = np.array([400, 450, 500, 550])
        rec = (x, x*0, 0, 20, 70)
        res = 0.3
        src = (0, 0, 0, 0, 0)
        freq = 10

        grid = emg3d.construct_mesh(
                frequency=freq,
                center=(0, 0, 0),
                properties=res,
                domain=[[0, 1000], [-25, 25], [-25, 25]],
                min_width_limits=20,
                center_on_edge=True,
        )

        model = emg3d.Model(grid, res)
        sfield = fields.get_source_field(grid, src, freq)
        efield = emg3d.solve(model, sfield, plain=True, verb=1)

        # epm = empymod.bipole(src, rec, [], res, freq, verb=1)
        epm = np.array([-1.27832028e-11+1.21383502e-11j,
                        -1.90064149e-12+7.51937145e-12j,
                        1.09602131e-12+3.33066197e-12j,
                        1.25359248e-12+1.02630145e-12j])
        e3d = fields.get_receiver(efield, rec)

        # 10 % is still OK, grid is very coarse for fast comp (2s)
        assert_allclose(epm, e3d, rtol=0.1)

        # Test with a list of receiver instance.
        rec_inst = [emg3d.RxElectricPoint((rec[0][i], rec[1][i], *rec[2:]))
                    for i in range(rec[0].size)]
        e3d_inst = fields.get_receiver(efield, rec_inst)
        assert_allclose(e3d_inst, e3d)

        # Only one receiver
        e3d_inst = fields.get_receiver(efield, rec_inst[0])
        assert_allclose(e3d_inst, e3d[0])

        # Ensure cubic and linear are different; and that 'cubic' is default.
        e3d_inst2 = fields.get_receiver(efield, rec_inst[0], method='linear')
        assert abs(e3d_inst) != abs(e3d_inst2)

        # Ensure responses outside and in the last cell are set to NaN.
        h = np.ones(4)*100
        grid = emg3d.TensorMesh([h, h, h], (-200, -200, -200))
        model = emg3d.Model(grid)
        sfield = fields.get_source_field(
                grid=grid, source=[0, 0, 0, 0, 0], frequency=10)
        out = emg3d.solve(model=model, sfield=sfield, plain=True, verb=0)
        off = np.arange(11)*50-250
        resp = out.get_receiver((off, off, off, 0, 0))
        assert_allclose(np.isfinite(resp),
                        np.r_[3*[False, ], 5*[True, ], 3*[False, ]])

        # Also if linearly interpolated
        resp = out.get_receiver((off, off, off, 0, 0), method='linear')
        assert_allclose(np.isfinite(resp),
                        np.r_[3*[False, ], 5*[True, ], 3*[False, ]])


def test_get_magnetic_field():
    # Check it does still the same (pure regression).
    dat = REGRES['reg_2']
    model = dat['model']
    efield = dat['result']
    hfield = dat['hresult']

    hout = fields.get_magnetic_field(model, efield)
    assert_allclose(hfield.field, hout.field)

    # Add some mu_r - Just 1, to trigger, and compare.
    dat = REGRES['res']
    efield = dat['Fresult']
    model1 = emg3d.Model(**dat['input_model'])
    model2 = emg3d.Model(**dat['input_model'], mu_r=1.)

    hout1 = fields.get_magnetic_field(model1, efield)
    hout2 = fields.get_magnetic_field(model2, efield)
    assert_allclose(hout1.field, hout2.field)

    # Test division by mu_r.
    model3 = emg3d.Model(**dat['input_model'], mu_r=2.)
    hout3 = fields.get_magnetic_field(model3, efield)
    assert_allclose(hout1.field, hout3.field*2)

    # Comparison to alternative.
    # Using very unrealistic value, unrealistic stretching, to test.
    grid = emg3d.TensorMesh(
        h=[[1, 100, 25, 33], [1, 1, 33.3, 0.3, 1, 1], [2, 4, 8, 16]],
        origin=(88, 20, 9))
    model = emg3d.Model(grid, mu_r=np.arange(1, grid.n_cells+1)/10)
    new = 10**np.arange(grid.n_edges)-grid.n_edges/2
    efield = fields.Field(grid, data=new, frequency=np.pi)
    hfield_nb = fields.get_magnetic_field(model, efield)
    hfield_np = alternatives.alt_get_magnetic_field(model, efield)
    assert_allclose(hfield_nb.fx, hfield_np.fx)
    assert_allclose(hfield_nb.fy, hfield_np.fy)
    assert_allclose(hfield_nb.fz, hfield_np.fz)

    # Test using discretize
    if discretize:
        h = np.ones(4)
        grid = emg3d.TensorMesh([h*200, h*300, h*400], (0, 0, 0))
        model = emg3d.Model(grid, property_x=3.24)
        sfield = fields.get_source_field(
                grid, (350, 550, 750, 30, 30), frequency=10)
        efield = emg3d.solve(model, sfield, plain=True, verb=0)
        mfield = fields.get_magnetic_field(model, efield).field
        dfield = grid.edge_curl*efield.field/sfield.smu0
        assert_allclose(mfield, dfield)


class TestPointVector:
    def test_basics_xdir_on_x(self):
        h = [2, 1, 1, 2]
        grid = emg3d.TensorMesh([h, h, h], (-3, -3, -3))

        # x-directed source in the middle
        vfield = fields._point_vector(grid, (0, 0, 0, 0, 0))

        # x: exact in the middle on the two edges
        assert_allclose(vfield.fx[1:-1, 2:-2, 2:-2].ravel(), [0.5, 0.5])
        # y: as exact "on" x-grid, falls to the right
        assert_allclose(vfield.fy[1:-1, 2:-1, 2:-2].ravel(), 0)
        # z: as exact "on" x-grid, falls to top
        assert_allclose(vfield.fz[1:-1, 2:-2, 2:-1].ravel(), 0)

    def test_basics_diag(self):
        h = [2, 1, 1, 2]
        grid = emg3d.TensorMesh([h, h, h], (-3, -3, -3))

        # Diagonal source in the middle
        vfield = fields._point_vector(grid, (0, 0, 0, 45, 45))

        # x: exact in the middle on the two edges
        assert_allclose(vfield.fx[1:-1, 2:-2, 2:-2].ravel(), [0.25, 0.25])

        # compare lower-left-front with upper-right-back
        assert_allclose(vfield.fx[1:-2, 1:-2, 1:-2].ravel(),
                        vfield.fx[2:-1, 2:-1, 2:-1].ravel()[::-1])

        # Source is symmetric horizontally, compare all fields are the same
        assert_allclose(vfield.fx[1:-2, 1:-2, 1:-2].ravel(),
                        vfield.fy[1:-2, 1:-2, 1:-2].ravel())

        assert_allclose(vfield.fx[2:-1, 2:-1, 2:-1].ravel(),
                        vfield.fy[2:-1, 2:-1, 2:-1].ravel())

        # The corner case
        vfield1 = fields._point_vector(grid, (2, 2, 0, 0, 0))
        assert_allclose(vfield1.fx[3:, 3:, 2:-2].ravel(), [0.5, 0.5])

    def test_warnings(self):
        h = np.ones(4)
        grid = emg3d.TensorMesh([h, h, h], (0, 0, 0))
        with pytest.raises(ValueError, match='Provided source outside grid'):
            fields._point_vector(grid, (5, 2, 2, 20, 10))


class TestPointVectorMagnetic:
    def test_basics_xdir_on_x(self):
        h = [2, 1, 1, 2]
        grid = emg3d.TensorMesh([h, h, h], (-3, -3, -3))

        # x-directed source in the middle
        vfield = fields._point_vector_magnetic(grid, (0, 0, 0, 0, 0), None)

        # x: exact in the middle on the two edges
        assert_allclose(vfield.fx, 0)
        # y: as exact "on" x-grid, falls to the right
        assert_allclose(abs(vfield.fy[2:-2, 1:-1, 1:-1:2]), 0.25)
        # z: as exact "on" x-grid, falls to top
        assert_allclose(abs(vfield.fz[2:-2, 1:-1:2, 1:-1]), 0.25)

    def test_basics_diag(self):
        h = [2, 1, 1, 2]
        grid = emg3d.TensorMesh([h, h, h], (-3, -3, -3))

        # Diagonal source in the middle
        vfield = fields._point_vector_magnetic(grid, (0, 0, 0, 45, 45), None)

        # x-field
        assert_allclose(vfield.fx[1, :, :], vfield.fx[2, :, :])
        assert_allclose(vfield.fx[1, 1:-1:2, 2], [-0.1767767, 0.1767767])
        assert_allclose(vfield.fx[1, 2, 1:-1:2], [0.125, -0.125])

        # Source is point symmetric horizontally
        assert_allclose(vfield.fx[1:-2, 1:-2, 1:-2].ravel(),
                        -vfield.fy[1:-2, 1:-2, 1:-2].ravel())
        assert_allclose(vfield.fx[2:-1, 2:-1, 2:-1].ravel(),
                        -vfield.fy[2:-1, 2:-1, 2:-1].ravel())

    @pytest.mark.skipif(discretize is None, reason="discretize not installed.")
    @pytest.mark.parametrize("frequency", [None, 1.0, -1.0])
    def test_vs_discretize(self, frequency):
        # Linear face interpolation and edge curl of discretize.
        rng = np.random.default_rng(11)
        grid = emg3d.TensorMesh(
                [rng.uniform(50, 150, 8), rng.uniform(50, 150, 7),
                 rng.uniform(50, 150, 9)], origin=(-400, -350, -450))
        coords = (13, -27, 41, 33, 21)

        rot = emg3d.electrodes.rotation(*coords[3:])
        interp = sum(
            r*grid.get_interpolation_matrix(coords[:3], f'faces_{c}')
            for r, c in zip(rot, 'xyz'))
        vfield = fields.Field(grid, frequency=frequency)
        vfield.field = -(grid.edge_curl.T @ interp.T).toarray().ravel()
        if frequency is not None:
            vfield.field /= -vfield.smu0

        out = fields._point_vector_magnetic(grid, coords, frequency)
        assert_allclose(out.field, vfield.field, rtol=1e-12, atol=0)

    def test_outside(self):
        grid = emg3d.TensorMesh([np.ones(4), ]*3, (0, 0, 0))
        with pytest.raises(ValueError, match='Provided source outside grid'):
            fields._point_vector_magnetic(grid, (5, 2, 2, 20, 10), None)


class TestDipoleVector:
    def test_basics_xdir_on_x(self):
        h = [2, 1, 1, 2]
        grid = emg3d.TensorMesh([h, h, h], (-3, -3, -3))

        # x-directed source in the middle
        source = np.array([[-0.5, 0, 0], [0.5, 0, 0]])
        vfield = fields._dipole_vector(grid, source)

        # x: exact in the middle on the two edges
        assert_allclose(vfield.fx[1:-1, 2:-2, 2:-2].ravel(), [0.5, 0.5])
        # y: as exact "on" x-grid, falls to the right
        assert_allclose(vfield.fy[1:-1, 2:-1, 2:-2].ravel(), 0)
        # z: as exact "on" x-grid, falls to top
        assert_allclose(vfield.fz[1:-1, 2:-2, 2:-1].ravel(), 0)

    def test_basics_diag(self):
        h = [2, 1, 1, 2]
        grid = emg3d.TensorMesh([h, h, h], (-3, -3, -3))

        # Diagonal source in the middle
        source = np.array([[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]])
        vfield = fields._dipole_vector(grid, source)

        # x: exact in the middle on the two edges
        assert_allclose(vfield.fx[1:-2, 1:-2, 1:-2].ravel(),
                        [0.03125, 0.09375, 0.09375, 0.28125])
        # compare lower-left-front with upper-right-back
        assert_allclose(vfield.fx[1:-2, 1:-2, 1:-2].ravel(),
                        vfield.fx[2:-1, 2:-1, 2:-1].ravel()[::-1])

        # Source is 3D symmetric, compare all fields are the same
        assert_allclose(vfield.fx[1:-2, 1:-2, 1:-2].ravel(),
                        vfield.fy[1:-2, 1:-2, 1:-2].ravel())

        assert_allclose(vfield.fx[1:-2, 1:-2, 1:-2].ravel(),
                        vfield.fz[1:-2, 1:-2, 1:-2].ravel())

        assert_allclose(vfield.fx[2:-1, 2:-1, 2:-1].ravel(),
                        vfield.fy[2:-1, 2:-1, 2:-1].ravel())

        assert_allclose(vfield.fx[2:-1, 2:-1, 2:-1].ravel(),
                        vfield.fz[2:-1, 2:-1, 2:-1].ravel())

    def test_basics_diag_large(self):
        h = [2, 1, 1, 2]
        grid = emg3d.TensorMesh([h, h, h], (-3, -3, -3))

        # Large diagonal source in the middle
        # x, y, z increasing
        source = np.array([[-2.5, -2.5, -2.5], [2.5, 2.5, 2.5]])
        vfield = fields._dipole_vector(grid, source)

        # Source is 3D symmetric, compare all fields are the same
        assert_allclose(vfield.fx[0, :2, :2].ravel(),
                        vfield.fy[:2, 0, :2].ravel())
        assert_allclose(vfield.fx[0, :2, :2].ravel(),
                        vfield.fz[:2, :2, 0].ravel())

        assert_allclose(vfield.fx[1, 1:3, 1:3].ravel(),
                        vfield.fy[1:3, 1, 1:3].ravel())
        assert_allclose(vfield.fx[1, 1:3, 1:3].ravel(),
                        vfield.fz[1:3, 1:3, 1].ravel())

        assert_allclose(vfield.fx[0, :2, :2].ravel(),
                        vfield.fx[3, 3:, 3:].ravel()[::-1])

        assert_allclose(vfield.fx[1, 1:3, 1:3].ravel(),
                        vfield.fx[2, 2:4, 2:4].ravel()[::-1])

        # Large diagonal source in the middle
        # x, z increasing, y decreasing
        source = np.array([[-2.5, 2.5, -2.5], [2.5, -2.5, 2.5]])
        vfield2 = fields._dipole_vector(grid, source)
        assert_allclose(vfield.fx, np.fliplr(vfield2.fx))
        assert_allclose(vfield.fy, -np.fliplr(vfield2.fy))
        assert_allclose(vfield.fz, np.fliplr(vfield2.fz))

        # Large diagonal source in the middle
        # x, z decreasing, y increasing
        source = np.array([[2.5, -2.5, 2.5], [-2.5, 2.5, -2.5]])
        vfield3 = fields._dipole_vector(grid, source)
        assert_allclose(vfield.fx, -np.fliplr(vfield3.fx))
        assert_allclose(vfield.fy, np.fliplr(vfield3.fy))
        assert_allclose(vfield.fz, -np.fliplr(vfield3.fz))

    def test_decimals(self):
        h1 = [2, 1, 1, 2]
        h2 = [2, 1.04, 1.04, 2]
        grid1 = emg3d.TensorMesh([h1, h1, h1], (-3, -3, -3))
        grid2 = emg3d.TensorMesh([h2, h2, h2], (-3, -3, -3))
        source = np.array([[-0.5, 0, 0], [0.5, 0, 0]])

        sfield1 = fields._dipole_vector(grid1, source)
        sfield2a = fields._dipole_vector(grid2, source, decimals=1)
        sfield2b = fields._dipole_vector(grid2, source)

        assert_allclose(sfield1.fx, sfield2a.fx)
        with pytest.raises(AssertionError, match='Not equal to tolerance'):
            assert_allclose(sfield1.fx, sfield2b.fx)

    def test_warnings(self):
        h = np.ones(4)
        grid = emg3d.TensorMesh([h, h, h], (0, 0, 0))
        source = np.array([[5, 2, 2], [2, 2, 2]])
        with pytest.raises(ValueError, match='Provided source outside grid'):
            fields._dipole_vector(grid, source)

        source = np.array([[2, 2, 2], [2, 2, 2]])
        with pytest.raises(ValueError, match='Provided finite dipole'):
            fields._dipole_vector(grid, source)

        # Create a BaseMesh and modify the widths, so _dipole_vector will
        # have to normalize.
        h = np.ones(4)
        grid = emg3d.meshes.BaseMesh([h, h, h], (0, 0, 0))
        grid.h = [grid.h[0], grid.h[1]*.3, grid.h[2]]
        source = np.array([[0, 1, 2], [3, 3, 2]])
        with pytest.warns(UserWarning, match='Normalizing Source'):
            fields._dipole_vector(grid, source)


@pytest.mark.parametrize("njit", [True, False])
def test_edge_curl_factor(njit):
    if njit:
        edge_curl_factor = fields._edge_curl_factor
    else:
        edge_curl_factor = fields._edge_curl_factor.py_func

    ex = 1*np.arange(1, 19).reshape((2, 3, 3), order='F')
    ey = 2*np.arange(1, 19).reshape((3, 2, 3), order='F')
    ez = 3*np.arange(1, 19).reshape((3, 3, 2), order='F')
    mx = np.zeros((3, 2, 2))
    my = np.zeros((2, 3, 2))
    mz = np.zeros((2, 2, 3))
    hx = np.array([10., 10])
    hy = np.array([20., 20])
    hz = np.array([30., 30])
    factor = 0.1*np.ones((2, 2, 2))*10*20*30

    edge_curl_factor(mx, my, mz, ex, ey, ez, hx, hy, hz, factor)
    assert_allclose(mx[1:-1, :, :], 0.005)  # (9/20 - 12/30) * 0.1
    assert_allclose(my[:, 1:-1, :], -0.01)  # (6/30 - 3/10) * 0.1
    assert_allclose(mz[:, :, 1:-1], 0.01)  # (2/10 - 2/20) * 0.1


@pytest.mark.parametrize("njit", [True, False])
def test_edge_curl_factor_adjoint(njit):
    if njit:
        edge_curl_factor_adjoint = fields._edge_curl_factor_adjoint
    else:
        edge_curl_factor_adjoint = fields._edge_curl_factor_adjoint.py_func

    # Dot-product test: <C e, m> = <e, C^T m>.
    rng = np.random.default_rng(3)
    hx = rng.uniform(1, 3, 4)
    hy = rng.uniform(1, 3, 3)
    hz = rng.uniform(1, 3, 5)
    nx, ny, nz = len(hx), len(hy), len(hz)
    zeta = rng.uniform(1, 2, (nx, ny, nz)) + 1j*rng.uniform(1, 2, (nx, ny, nz))
    e = [rng.standard_normal(s) for s in
         [(nx, ny+1, nz+1), (nx+1, ny, nz+1), (nx+1, ny+1, nz)]]
    m = [rng.standard_normal(s) for s in
         [(nx+1, ny, nz), (nx, ny+1, nz), (nx, ny, nz+1)]]

    ce = [np.zeros(v.shape, dtype=complex) for v in m]
    fields._edge_curl_factor(*ce, *e, hx, hy, hz, zeta)
    ctm = [np.zeros(v.shape, dtype=complex) for v in e]
    edge_curl_factor_adjoint(*ctm, *m, hx, hy, hz, zeta)

    lhs = sum(np.sum(a*b) for a, b in zip(ce, m))
    rhs = sum(np.sum(a*b) for a, b in zip(e, ctm))
    assert_allclose(lhs, rhs)


@pytest.mark.parametrize("method", ['cubic', 'linear'])
@pytest.mark.parametrize("electric", [True, False])
def test_interpolation_adjoint(electric, method):
    # Dot-product test with the interpolation of get_receiver:
    # <P f, s> = <f, P^T s>.
    rng = np.random.default_rng(5)
    grid = emg3d.TensorMesh(
            [rng.uniform(50, 150, 12), rng.uniform(50, 150, 10),
             rng.uniform(50, 150, 9)], origin=(-600, -500, -450))
    field = fields.Field(grid, frequency=1.0, electric=electric)
    field.field = (rng.standard_normal(field.field.size) +
                   1j*rng.standard_normal(field.field.size))
    nrec = 4
    coords = (rng.uniform(-300, 300, nrec), rng.uniform(-250, 250, nrec),
              rng.uniform(-200, 200, nrec), rng.uniform(-180, 180, nrec),
              rng.uniform(-90, 90, nrec))
    strength = rng.standard_normal(nrec) + 1j*rng.standard_normal(nrec)

    resp = field.get_receiver(coords, method=method)
    vfield = fields._interpolation_adjoint(
            grid, coords, strength, frequency=1.0, electric=electric,
            method=method)
    assert vfield.electric == electric
    assert_allclose(np.sum(resp*strength), np.sum(field.field*vfield.field))


@pytest.mark.skipif(discretize is None, reason="discretize not installed.")
@pytest.mark.parametrize("electric", [True, False])
def test_interpolation_adjoint_linear_vs_discretize(electric):
    # Linear: As discretize, also between the boundary and the outermost
    # field location (nearest value), which can happen for sources.
    rng = np.random.default_rng(6)
    grid = emg3d.TensorMesh(
            [rng.uniform(50, 150, 6), rng.uniform(50, 150, 5),
             rng.uniform(50, 150, 7)], origin=(0, 0, 0))
    loc = 'edges' if electric else 'faces'
    for xyz in [(0.2*grid.h[0][0], 150, 160), (310, 260, 370),
                (grid.nodes_x[-1], grid.nodes_y[-1], grid.nodes_z[-1])]:
        coords = (*xyz, 33, 21)
        rot = emg3d.electrodes.rotation(*coords[3:])
        ref = sum(r*grid.get_interpolation_matrix(xyz, f'{loc}_{c}')
                  for r, c in zip(rot, 'xyz')).toarray().ravel()
        vfield = fields._interpolation_adjoint(
                grid, tuple(np.atleast_1d(c) for c in coords), np.ones(1),
                electric=electric, method='linear')
        assert_allclose(vfield.field, ref, atol=1e-14)


def test_get_magnetic_field_adjoint():
    # Dot-product test: <C e, h> = <e, C^T h>, also with mu_r.
    rng = np.random.default_rng(7)
    grid = emg3d.TensorMesh(
            [rng.uniform(50, 150, 6), rng.uniform(50, 150, 5),
             rng.uniform(50, 150, 4)], origin=(0, 0, 0))
    model = emg3d.Model(grid, rng.uniform(0.1, 10, grid.shape_cells),
                        mu_r=rng.uniform(1, 3, grid.shape_cells))
    efield = fields.Field(grid, frequency=2.0)
    efield.field = rng.standard_normal(efield.field.size)
    hfield = fields.Field(grid, frequency=2.0, electric=False)
    hfield.field = rng.standard_normal(hfield.field.size)

    ce = fields.get_magnetic_field(model, efield)
    cth = fields._get_magnetic_field_adjoint(model, hfield)
    assert cth.electric
    assert_allclose(np.sum(ce.field*hfield.field),
                    np.sum(efield.field*cth.field))


@pytest.mark.skipif(discretize is None, reason="discretize not installed.")
def test_reciprocity():
    frequency = 1
    center = (1_000, 10_000, 100_000)
    grid = emg3d.construct_mesh(
        center=center,
        frequency=frequency,
        properties=frequency,
        distance=[-400, 800],
        center_on_edge=True,
    )

    # Random model parameters
    model = emg3d.Model(grid, (np.random.rand(grid.n_cells)+1)*10)
    c = (0, 0, 0, 0, 0)

    # Random angles
    azm0, azm1 = np.random.randint(91), np.random.randint(91)
    ele0, ele1 = np.random.randint(91), np.random.randint(91)

    srcrec0 = [[emg3d.TxElectricPoint, emg3d.RxElectricPoint],
               [emg3d.TxMagneticPoint, emg3d.RxMagneticPoint]]
    srcrec1 = [[emg3d.RxElectricPoint, emg3d.TxElectricPoint],
               [emg3d.RxMagneticPoint, emg3d.TxMagneticPoint]]

    # print(f"   loc1  /  loc2   :   azm  /  ele   :  NMRSD (%)\n{98*'-'}")
    for loc0 in srcrec0:
        for loc1 in srcrec1:

            coo1 = (center[0]+300, center[1]+200, center[2]+400, azm0, ele0)
            coo2 = (center[0]+800, center[1]+700, center[2]+500, azm1, ele1)

            field1 = emg3d.solve_source(
                    model=model, source=loc0[0](coo1), frequency=frequency)
            field2 = emg3d.solve_source(
                    model=model, source=loc1[1](coo2), frequency=frequency)

            if loc1[0](c).xtype == 'magnetic':
                field1 = fields.get_magnetic_field(model, field1)
            if loc0[1](c).xtype == 'magnetic':
                field2 = fields.get_magnetic_field(model, field2)

            resp1 = field1.get_receiver(loc1[0](coo2), 'linear')[0]
            resp2 = field2.get_receiver(loc0[1](coo1), 'linear')[0]

            nrmsd = 200.0*abs(resp1-resp2)/(abs(resp1)+abs(resp2))
            # print(f" {str(loc0[0])[25:28]}-{str(loc1[0])[25:28]} /"
            #       f" {str(loc1[1])[25:28]}-{str(loc0[1])[25:28]}"
            #       f" : {azm0:03d};{azm1:03d}/{ele0:03d};{ele1:03d}"
            #       f" : {nrmsd:6.2f}    {resp1:+.4e}; {resp2:+.4e}")

            assert nrmsd < 1.0


def test_all_dir():
    assert set(fields.__all__) == set(dir(fields))
