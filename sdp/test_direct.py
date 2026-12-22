"""Independent checks of projection, orbit constraints and local SOS bounds."""

import json
import unittest
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mosek as m
import numpy as np
from scipy import sparse

from . import packed
from .coordinates import basis, metric
from .direct import bond_blocks, check_archive, columns, estimate, sectors, solve
from .joint import write_matrix
from .replay_direct import replay
from .line_analysis import channels, line_sizes, scalar_trace
from .line_ablation import constrain, cross_indices, direction, geometry, max_cross
from .square_cuts import add_cut
from .verify_direct import local_matrix, psd_penalty


class DirectTest(unittest.TestCase):
    def test_plaquette_line_cross(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            src = root/'coords'
            src.mkdir()
            # The last two supports cross the periodic seam.
            shapes = [[0, 3, 6, 9], [270, 0, 30, 60], [297, 270, 27, 0]]
            self.assertEqual([geometry(w) for w in shapes], [1, 1, 2])
            with self.assertRaises(ValueError):
                geometry([0, 3, 6, 33])
            words = [[0, 3], [0, 3, 6]] + shapes*6
            (root/'witness.toml').write_text(f'[[groups]]\nwords={words}\n')
            maps = {}
            for k in range(21):
                for n in (3, 6, 6, 3, 1):
                    maps[f'{k}_{len(maps)}'] = np.eye(len(words))[:2+3*n]
            np.savez(src/'lift.npz', **maps)
            model = dict(L=10, basis='oi', coordinates=True, blocks=[len(u) for u in maps.values()])
            indices = cross_indices(src, model, 'plaquette')
            self.assertEqual(sum(len(a)*len(b) for a,b in indices.values()), 3822)
            for lines, squares in indices.values():
                self.assertTrue(all(geometry(words[i]) == 1 for i in lines))
                self.assertTrue(all(geometry(words[i]) == 2 for i in squares))

    def test_line_degree_selection(self):
        # Synthetic lift with the real multiplicities, but a permuted row order.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            src = root/'coords'
            src.mkdir()
            words = [[0, 3]]*24 + [[0, 3, 6]]*18 + [[0, 3, 6, 9]]*12
            (root/'witness.toml').write_text(f'[[groups]]\nwords={words}\n')
            maps = {}
            for k in range(21):
                for spin, (two, three, four) in enumerate(((24, 6, 6), (24, 18, 12),
                                                            (24, 12, 12), (0, 6, 6))):
                    rows = [*range(42, 42+four), *range(two), *range(24, 24+three)]
                    maps[f'{k}_{len(maps)}'] = np.eye(len(words))[rows]
            np.savez(src/'lift.npz', **maps)
            model = dict(L=10, basis='line4', coordinates=True, blocks=[len(u) for u in maps.values()])
            pairs = cross_indices(src, model, '2x4')
            triples = cross_indices(src, model, '3x4')
            self.assertNotIn(3, pairs)
            self.assertIn(3, triples)
            np.testing.assert_array_equal(pairs[0][0], np.arange(6, 30))
            np.testing.assert_array_equal(triples[0][0], np.arange(30, 36))
            np.testing.assert_array_equal(triples[0][1], np.arange(6))

    def test_line_cross_constraint(self):
        self.assertEqual(direction([0, 3, 6, 9]), 1)
        self.assertEqual(direction([0, 30, 60, 90]), 2)
        self.assertEqual(direction([0, 3]), 0)
        with self.assertRaises(ValueError):
            direction([0, 3, 30, 33])
        indices = {0: (np.array([1, 3]), np.array([2]))}
        # Row zero represents the shared lower-order operators.
        a = np.array([[1., 2., 3., 4.], [2., 1., -.2, .7],
                      [3., -.2, 1., .1], [4., .7, .1, 1.]])
        self.assertEqual(max_cross([a[np.triu_indices(4)]], indices, [4]), .2)
        with m.Task() as task:
            task.appendbarvars([4])
            task.appendcons(1)
            self.assertEqual(constrain(task, indices, [4]), 2)
            self.assertEqual(task.getnumcon(), 3)
            for row in (1, 2):
                self.assertEqual(task.getconbound(row), (m.boundkey.fx, 0., 0.))

    def test_operator_spin_counts(self):
        # Four vector indices have three invariant pairings. Swapping two
        # indices fixes only the pairing that joins those two indices.
        self.assertEqual(scalar_trace([0, 1, 2, 3]), 3)
        self.assertEqual(scalar_trace([1, 0, 2, 3]), 1)
        self.assertEqual(scalar_trace([1, 0, 3, 2]), 3)
        rows = list(line_sizes())
        self.assertEqual([r['rows'] for r in rows], [38101, 54301, 102901, 248701])
        self.assertEqual([r['max_block'] for r in rows], [43, 55, 85, 158])
        # Independent counts from the assembled standard and line4 models.
        self.assertEqual([r['moments'] for r in rows[:2]], [12636, 23528])

    def test_signed_sos_channels(self):
        # (2 X0 X1 - X0 X1 X2 X3)^2 = 5 I - 4 X2 X3.
        with TemporaryDirectory() as directory:
            d = Path(directory)
            (d/'witness.toml').write_text(
                'L=4\nscale=1\n[[groups]]\nwords=[[0,3],[0,3,6,9]]\n'
                '[[groups.blocks]]\nfactor_re=[2,-1]\nfactor_im=[0,0]\n'
                f'wave_re={[4]+[0]*15}\nwave_im={[0]*16}\n')
            data = channels(d)
            self.assertEqual(data['global_sos']['constant'], 5)
            self.assertEqual(data['pairs']['2x4']['nn'], -4)
            self.assertEqual(data['pairs']['4x4']['constant'], 1)
            self.assertEqual(data['line_pairs']['parallel']['constant'], 1)

    def test_save_only(self):
        with TemporaryDirectory() as directory, patch.object(m.Task, 'optimize') as optimize:
            src = Path(directory)
            out = src/'archive'
            (src/'model.toml').write_text('variant="baseline"\nmoments=1\nblocks=[2]\nL=4\n')
            (src/'words.txt').write_text('\n2 5\n')
            with (src/'coefficients.bin').open('wb') as f:
                np.array([1.]).tofile(f)
                np.array([0, 2, 3], dtype=np.int64).tofile(f)
                np.array([0, 3, 1], dtype=np.int32).tofile(f)
                np.array([1., 1., .5]).tofile(f)
            dims = solve(src, out, (), 1, save_only=True)
            self.assertEqual((dims['barvar'], dims['con']), (1, 1))
            with self.assertRaises(ValueError):
                check_archive(out, dict(dims, con=2), ())
            self.assertFalse((out/'archive.json').exists())
            check_archive(out, dims, ())
            self.assertEqual(json.loads((out/'archive.json').read_text())['dimensions'], dims)
            self.assertFalse((out/'status.json').exists())
            with self.assertRaises(FileExistsError):
                solve(src, out, (), 1, save_only=True)
            optimize.assert_not_called()

    def test_replay_thread_override(self):
        with TemporaryDirectory() as directory:
            src = Path(directory)
            (src/'coords').mkdir()
            metadata = ('variant="baseline"\nmoments=1\nblocks=[2]\nL=10\n'
                        'pair_reduced=true\ncoordinates=true\n')
            for folder in [src, src/'coords']:
                (folder/'model.toml').write_text(metadata)
            (src/'coords'/'words.txt').write_text('\n2 5\n')
            archive = src/'direct.task.gz'
            with m.Task() as task:
                task.putintparam(m.iparam.num_threads, 27)
                task.appendbarvars([2])
                task.appendcons(1)
                task.appendvars(1)
                task.writedata(str(archive))
            original = archive.read_bytes()
            with (patch('sdp.replay_direct.columns', return_value=([0], [], [], np.ones((1, 1)))),
                  patch('sdp.replay_direct.sectors', return_value=[]),
                  patch('sdp.replay_direct.optimize_and_export') as optimize):
                def check_threads(task, *args, **kwargs):
                    self.assertEqual(task.getintparam(m.iparam.num_threads), 1)
                    self.assertTrue(kwargs['replay'])

                optimize.side_effect = check_threads
                replay(src, src/'result')
                optimize.assert_called_once()
                with self.assertRaises(FileExistsError):
                    replay(src, src/'result')
                with self.assertRaises(ValueError):
                    replay(src, src/'result2', threads=0)
            self.assertEqual(archive.read_bytes(), original)

    def test_local_cut(self):
        with m.Task() as task:
            task.appendvars(3)
            task.appendcons(2)
            g = np.array([1., -2., .25])
            add_cut(task, g)
            self.assertEqual(task.getnumcon(), 3)
            self.assertEqual(task.getconbound(2)[:2], (m.boundkey.lo, 0.))
            np.testing.assert_array_equal([task.getaij(2, i) for i in range(3)], g)
            with self.assertRaises(ValueError):
                add_cut(task, -g)

    def test_support_coordinates(self):
        a = sparse.csc_matrix([[1., 2., 3., 4.], [1., 4., 5., 8.]])
        b = sparse.csc_matrix([[1., 3., 1., -3.], [0., 6., 2., -6.]])
        labels = np.array([0, 1, 2, 1])
        expected = (a.T @ a).toarray()*(labels[:, None] == labels)
        np.testing.assert_allclose(metric(a, labels).toarray(), expected)
        t = basis([a, b], [[1, 3], [2]], 4)
        self.assertEqual(np.linalg.matrix_rank(t.toarray()), 4)
        for block in (a, b):
            # The two supports are interleaved in the original file.
            self.assertEqual(np.count_nonzero(np.linalg.norm((block @ t).toarray()[:, [1, 3]], axis=0) > 1e-10), 1)
        v = np.array([1., -2.])
        local = np.array([.5, .25])
        lhs = (a @ t).T @ v + t[[1, 2], :].T @ local
        np.testing.assert_allclose(lhs, t.T @ (a.T @ v + [0., .5, .25, 0.]))
        # A missing direction in one group must not be dropped.
        np.testing.assert_allclose(basis([a], [[1, 3], [2]], 4).toarray(), np.eye(4))

    def test_packed_trace(self):
        rng = np.random.default_rng(4)
        n = 7
        a = rng.normal(size=(5, n, n))
        a = a+a.transpose(0, 2, 1)
        lower = sparse.csc_matrix(np.tril(a).transpose(0, 2, 1).reshape(5, -1).T)
        coeff = packed.pack(lower, n)
        q = rng.normal(size=(n, n))
        q = q @ q.T
        i, j = np.triu_indices(n)
        z = q[i, j]*np.where(i == j, 1., np.sqrt(2.))
        np.testing.assert_allclose(z @ coeff, np.einsum('ij,kij->k', q, a))
        np.testing.assert_allclose(packed.unpack(np.r_[3., z], [1, len(z)+1], 0, n), q[i, j])
        with self.assertRaises(ValueError):
            packed.pack(lower[np.arange(n*n).reshape(n, n).T.ravel()], n)

    def test_packed_task(self):
        # min tr(Q) subject to 2 Q_01=1, Q positive semidefinite.
        with TemporaryDirectory() as tmp, m.Task() as task:
            path = Path(tmp)/'coefficients.bin'
            with path.open('wb') as f:
                np.array([1.]).tofile(f)
                write_matrix(f, sparse.csc_matrix([[1., 0.], [0., 1.], [0., 0.], [1., 0.]]))
            with path.open('rb') as f:
                offsets = packed.assemble(task, f, {'moments': 1, 'blocks': [2]})
            self.assertEqual(offsets, [0, 3])
            self.assertEqual(task.getnumacc(), 1)
            self.assertAlmostEqual(task.getaij(0, 1), np.sqrt(2.))
            self.assertEqual([task.getcj(j) for j in range(3)], [1., 0., 1.])

    def test_spectrum(self):
        # Include each shared order, including an 8-site tensor where the
        # 105 Cartesian pairings have a nontrivial kernel.
        words = [(), ((0, 0), (1, 0)), ((0, 1), (1, 2), (6, 2), (7, 1)),
                 ((0, 0), (1, 0), (2, 1), (6, 2), (7, 2), (8, 1)),
                 ((0, 1), (1, 1), (2, 0), (6, 0), (7, 2), (8, 2), (12, 0), (13, 0))]
        shape = (3, 3)
        links, diff, terms, t = columns(words, 6, shape)
        self.assertEqual(links, list(range(len(words))))
        self.assertEqual(len(diff), 331)
        x = np.random.default_rng(23).integers(-9, 10, size=t.shape[1])/1024
        local = {'shape': shape, 'words': words, 'differences': diff, 'x': x.tolist()}
        mat, den, _ = local_matrix(local, 6, defaultdict(int), 1)
        ref = np.linalg.eigvalsh(mat.astype(float)/float(den))
        spectrum = []
        for _, swaps, bases in sectors(shape):
            for u, a in zip(bases, bond_blocks(swaps, bases, terms, t), strict=True):
                n = u.shape[1]
                block = np.zeros((n, n))
                i, j = np.triu_indices(n)
                block[i, j] = (a @ x)/np.where(i == j, 1, np.sqrt(2))
                spectrum.extend(np.linalg.eigvalsh(block, UPLO='U'))
        np.testing.assert_allclose(np.sort(spectrum), ref, atol=1e-12, rtol=0)

    def test_orbit_validation(self):
        local = {'shape': [3, 4], 'words': [[]], 'differences': [[[[0, 1]], [[0, 5]]]], 'x': [0, 1]}
        with self.assertRaisesRegex(ValueError, 'Inequivalent'):
            local_matrix(local, 6, defaultdict(int), 1)

    def test_full_width_patch(self):
        # Translating across the periodic seam must preserve the same column.
        words = [(), ((0, 0), (1, 0)), ((3, 0), (0, 0))]
        links, _, _, matrix = columns(words, 4, (3, 4))
        self.assertEqual(links, [0, 1, 2])
        np.testing.assert_allclose(matrix[:, 1].toarray(), matrix[:, 2].toarray())

    def test_psd_penalty(self):
        a = np.array([[1, 2], [2, 1]], dtype=object)
        penalty, minimum = psd_penalty(a, 8)
        self.assertAlmostEqual(minimum, -0.125)
        self.assertGreaterEqual(penalty, Fraction(1, 8))
        self.assertLess(float(penalty), 0.125000001)

    def test_resource_count(self):
        for shape, maximum, entries in [((3, 3), 14, 681), ((3, 4), 84, 26740), ((4, 4), 952, 4430970)]:
            data = estimate([()], 6, shape)
            self.assertEqual((data['max_block'], data['entries']), (maximum, entries))
            if shape != (4, 4):
                dims = [u.shape[1] for _, _, bases in sectors(shape) for u in bases]
                self.assertEqual(sum(n*(n+1)//2 for n in dims), entries)
