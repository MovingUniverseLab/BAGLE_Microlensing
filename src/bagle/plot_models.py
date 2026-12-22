from bagle import model
import numpy as np
import pylab as plt
import matplotlib.animation as animation
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import pdb

    
def get_source_pos(z, m1, m2, z1, z2, m3=0.0, z3=0.0):
    """
    Inverse-ray-shoot source position for a 2- or 3-lens system.

    Units must be consistent (Einstein radii, or arcsec with
    masses in ``arcsec^2``). Positions are complex.

    Parameters
    ----------
    z : array_like
        Image-plane positions.
    m1, m2 : float
        Lens masses (same units as ``z^2``).
    z1, z2 : complex
        Lens positions.
    m3, z3 : float or complex, optional
        Tertiary mass and position. Ignored when ``m3 == 0``.

    Returns
    -------
    w : ndarray, complex
        Source-plane positions.
    """
    w = z - m1 / np.conj(z - z1) - m2 / np.conj(z - z2)
    if m3 != 0:
        w = w - m3 / np.conj(z - z3)
    return w


def _model_is_photastrom(mmodel):
    """True when the model stores sky positions in arcsec.

    Parameters
    ----------
    mmodel
        BAGLE model instance.

    Returns
    -------
    flag : bool
    """
    return bool(getattr(mmodel, 'astrometryFlag', False))


def _model_thetaE_plot(mmodel):
    """``thetaE_amp`` for mas-scaled caustic plots, else ``None``.

    Parameters
    ----------
    mmodel
        BAGLE model instance.

    Returns
    -------
    thetaE_amp : float or None
    """
    if _model_is_photastrom(mmodel) and hasattr(mmodel, 'thetaE_amp'):
        return mmodel.thetaE_amp
    return None


def _resolved_lens_complex(mmodel, t):
    """Complex lens positions in the model's native units.

    Parameters
    ----------
    mmodel
        BAGLE model instance.
    t : array_like
        Times (MJD).

    Returns
    -------
    zs : list of complex
        One position per lens at the first epoch.
    masses : list of float
        Native masses (``m1``, ``m2``, optional ``m3``).
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    xL = np.asarray(mmodel.get_resolved_lens_astrometry(t), dtype=float)
    # Phot-only / PhotAstrom lenses are (N, nL, 2); a single lens is (N, 2).
    if xL.ndim == 2:
        xL = xL[:, None, :]
    zs = [xL[0, i, 0] + 1j * xL[0, i, 1] for i in range(xL.shape[1])]
    masses = [float(np.asarray(mmodel.m1).reshape(-1)[0])]
    if hasattr(mmodel, 'm2'):
        masses.append(float(np.asarray(mmodel.m2).reshape(-1)[0]))
    if hasattr(mmodel, 'm3') and len(zs) >= 3:
        masses.append(float(np.asarray(mmodel.m3).reshape(-1)[0]))
    return zs, masses

def get_magnification_map_old(psbl, duration=0.05, time_steps=300):
    """
    For a given PSBL model, plot the source trajectory on top 
    of the magnification map.

    Parameters
    ----------
    psbl : model.PSBL object
        The PSBL model to use for plotting.
        
    duration : float
        Total time to plot, in units of tE.

    time_steps : int
        Number of time steps to plot for source trajectory
    """

    # An 8000 x 8000 grid takes a few seconds to run.

    # Get lenses info
    m1 = psbl.m1
    m2 = psbl.m2
    _xL = psbl.get_resolved_lens_astrometry(t=psbl.t0)
    xL1_0, xL2_0 = _xL[:, 0], _xL[:, 1]
    z1 = xL1_0[0][0] + 1j*xL1_0[0][1]
    z2 = xL2_0[0][0] + 1j*xL2_0[0][1]

    # Set up magnification map grid, centered on lens.
    # zgrid are the image positions, where the shots end.
    # We want to find where they start (source plane), i.e.
    # inverse ray shooting
    grid_center = psbl.xL0
    grid_size = 10 * psbl.sep # Probably a better way to do this...
    plot_radius = 5 * psbl.sep

    xmin = grid_center[0] - grid_size
    xmax = grid_center[0] + grid_size
    ymin = grid_center[1] - grid_size
    ymax = grid_center[1] + grid_size

    x = np.linspace(xmin, xmax, 8000)
    y = np.linspace(ymin, ymax, 8000)
    xgrid, ygrid = np.meshgrid(x,y)
    zgrid = xgrid + 1j*ygrid

    # Get the source positions 
    w_points = get_source_pos(zgrid, m1, m2, z1, z2)

    # There's a few points that get shot out far away
    # This trims them out
    dist2 = (w_points.real**2 + w_points.imag**2)

    # Separate into real and imaginary componenest for plotting
    wreal = w_points[np.where(dist2 < plot_radius)].real
    wimag = w_points[np.where(dist2 < plot_radius)].imag

    # FIXME: CHECK THIS 
    # Source - lens position 
    # (trajectory of source in the lens rest frame)
    tmin = psbl.t0 - ((duration / 2.0) * psbl.tE)
    tmax = psbl.t0 + ((duration / 2.0) * psbl.tE)
    dt_in_years = np.linspace(tmin, tmax, time_steps)
    xLS_unlensed = (psbl.xS0 - psbl.xL0) + np.outer(dt_in_years, psbl.muS - psbl.muL) * 1e-3

    # Plotting boundaries
    plot_xmin = min(np.min(xLS_unlensed[:,0]), xmin)
    plot_xmax = max(np.max(xLS_unlensed[:,0]), xmax)
    plot_ymin = min(np.min(xLS_unlensed[:,1]), ymin)
    plot_ymax = max(np.max(xLS_unlensed[:,1]), ymax)

    plt.figure(1, figsize=(6,6))
    plt.clf()
    # magnification map and lenses
    val = plt.hist2d(wreal, wimag, bins=500, norm = mpl.colors.LogNorm(), cmap = 'viridis')
    plt.scatter(z1.real, z1.imag, s = 5, color = 'black',
             marker = '.', label = 'Lens 1')
    plt.scatter(z2.real, z2.imag, s = 5, color = 'black',
             marker = 'v', label = 'Lens 2')

    # Source trajectory 
    plt.plot(xLS_unlensed[:,0], xLS_unlensed[:,1], color = 'red')
    plt.xlim(plot_xmin, plot_xmax)
    plt.ylim(plot_ymin, plot_ymax)
    plt.colorbar(val[3])
    plt.legend()
    plt.show()
    
def animate_PSBL(psbl, duration=10, time_steps=300, outfile='psbl_movie'):
    """
    Make an animated GIF of a point-source binary-lens event. Animate the photometry
    and the astrometry. 

    Inputs
    ----------
    psbl : model.PSBL object
        The PSBL model to use for plotting.
    duration : float
        The total time to plot, in units of tE.
    
    """
    tmin = psbl.t0 - ((duration / 2.0) * psbl.tE)
    tmax = psbl.t0 + ((duration / 2.0) * psbl.tE)
    t = np.linspace(tmin, tmax, time_steps)

    # Fetch the array of images and amplifications.
    # Calculate only once for speed-ups.
    img, amp = psbl.get_all_arrays(t)
    
    # Position of source
    
    _xL = psbl.get_resolved_lens_astrometry(t)
    rL_1, rL_2 = _xL[:, 0], _xL[:, 1]
    rS = psbl.get_astrometry_unlensed(t)
    rS_img = psbl.get_astrometry(t, image_arr=img, amp_arr=amp)
    # Drop the single-source axis: [N_times, N_images, 2].
    rS_img_all = psbl.get_resolved_astrometry(t, image_arr=img, amp_arr=amp)[:, 0]
    pS = psbl.get_photometry(t, amp_arr=amp)

    # Convert arcsec to milli-arcsec:
    rL_1 *= 1e3
    rL_2 *= 1e3
    rS *= 1e3
    rS_img *= 1e3
    rS_img_all *= 1e3

    plt.close(3)
    plt.figure(3, figsize=(12, 4))
    fig = plt.gcf()

    ax1 = plt.axes([0.08, 0.17, 0.3, 0.78])
    ax2 = plt.axes([0.48, 0.17, 0.3, 0.78])
    plt.subplots_adjust(wspace=0.44, left=0.1)
    
    # creates many different lines
    # Lines: unlensed source, lens1, lens2, lensed source (unresolved), photometry
    # Lines: lensed source image1, image2, image3, image4, image5)
    line1, = ax1.plot(rS[:, 0], rS[:, 1], 'b--', alpha=0.5,
                         label="Source, unlensed")
    line2, = ax1.plot([], 'k*', markersize=6, alpha=0.5,
                          label="Lens 1")
    line3, = ax1.plot([], 'k*', markersize=6, alpha=0.5, color='grey',
                          label="Lens 2")
    line4, = ax1.plot([], 'r-', label='Source, lensed, unresolved')
    line5, = ax2.plot(t - psbl.t0, pS, 'r-')

    ttext = ax2.text(0.98, 0.98, 'Time', fontsize=10,
                          horizontalalignment='right',
                          verticalalignment='top',
                          transform=ax2.transAxes)
                          

    lines = [line1, line2, line3, line4, line5, ttext]
    
    for ii in range(5):
        if ii == 0:
            label = 'Source, lensed images'
        else:
            label = ''
            
        line_tmp, = ax1.plot([], 'r.', markersize=6, alpha=0.5, color='purple',
                                 label=label)
        lines.append(line_tmp)

    ast_lim = np.max(np.abs(np.concatenate([rL_1, rL_2, rS, rS_img]).flatten()))
    pho_lim = np.max(pS)
    
    ax1.set_xlabel(r'$\Delta \alpha^*$ (mas)')
    ax1.set_ylabel(r'$\Delta \delta$ (mas)')
    ax1.set_xlim(ast_lim, -ast_lim)
    ax1.set_ylim(-ast_lim, ast_lim)
    ax1.legend(fontsize=8)
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("Brightness (mag)")
    ax2.invert_yaxis()

    # Print out all of the parameters.
    plt.figtext(0.802, 0.8, 'PSBL Model')

    fmt0 = r'M$_{{L1}}$ = {0:.2f} M$_\\odot$'
    fmt1 = r'M$_{{L2}}$ = {0:.2f} M$_\\odot$'
    fmt2 = r'sep = {0:.1e} arcsec'
    fmt3 = r'$\alpha$ = {0:.2f} deg'
    fmt4 = r'$\beta$ = {0:.1f} mas'
    fmt5 = r'x$_{{S0}}$ = [{0:.4f}, {1:.4f}] arcsec'
    fmt6 = r'$\mu_L$ = [{0:.2f}, {1:.2f}] mas/yr'
    fmt7 = r'$\mu_S$ = [{0:.2f}, {1:.2f}] mas/yr'
    fmt8 = r'd$_L$ = {0:.0f} pc'
    fmt9 = r'd$_S$ = {0:.0f} pc'
    fmt10 = r'mag$_S$ = {0:.2f} mag'
    fmt11 = r'b$_{{sff}}$ = {0:.3f}'
    dy = 0.05
    plt.figtext(0.805, 0.75-0*dy, fmt0.format(psbl.mLp), fontsize=12)
    plt.figtext(0.805, 0.75-1*dy, fmt1.format(psbl.mLs), fontsize=12)
    plt.figtext(0.805, 0.75-2*dy, fmt2.format(psbl.sep), fontsize=12)
    plt.figtext(0.805, 0.75-3*dy, fmt3.format(psbl.alpha), fontsize=12)
    plt.figtext(0.805, 0.75-4*dy, fmt4.format(psbl.beta), fontsize=12)
    plt.figtext(
        0.805, 0.75-5*dy,
        fmt5.format(psbl.xS0[0, 0], psbl.xS0[0, 1]), fontsize=12)
    plt.figtext(0.805, 0.75-6*dy, fmt6.format(psbl.muL[0], psbl.muL[1]), fontsize=12)
    plt.figtext(0.805, 0.75-7*dy, fmt7.format(psbl.muS[0], psbl.muS[1]), fontsize=12)
    plt.figtext(0.805, 0.75-8*dy, fmt8.format(psbl.dL), fontsize=12)
    plt.figtext(0.805, 0.75-9*dy, fmt9.format(psbl.dS), fontsize=12)
    for ff, mag_src_val in enumerate(psbl.mag_src):
        plt.figtext(0.805, 0.75-(10+ff*2)*dy, fmt10.format(mag_src_val), fontsize=12)
        plt.figtext(0.805, 0.75-(11+ff*2)*dy, fmt11.format(psbl.b_sff[ff]), fontsize=12)


    # this function is called at every frame,
    # with i being the number of the frame that it's currently on
    def update(i, t, rL_1, rL_2, rS, rS_img, rS_img_all, pS, lines):
        lines[0].set_data(rS[:i+1, 0], rS[:i+1, 1])
        lines[1].set_data([rL_1[i, 0]], [rL_1[i, 1]])
        lines[2].set_data([rL_2[i, 0]], [rL_2[i, 1]])
        lines[3].set_data(rS_img[:i+1, 0], rS_img[:i+1, 1])
        lines[4].set_data(t[:i+1] - psbl.t0, pS[:i+1])
        lines[5].set_text('time = {0:.0f} days'.format(t[i] - psbl.t0))

        for jj in range(5):
            lines[6+jj].set_data([rS_img_all[i, jj, 0]], [rS_img_all[i, jj, 1]])
        
        return lines
    
    """
    FuncAnimation takes in lots of arguments
    
    fig = background figure
    
    update = function that is called every frame
    
    len(tau) = the number of frames, so now the first argument
    passed into update (i) will be (0,1,2...len(tau))
    
    fargs specifies the other arguments to pass into update
    
    blit being true means that each frame, if there are elements
    of it that don't change from the last frame,
    it won't replot them, so this makes it faster
    
    interval = number of milliseconds between each frame
    alternatively you can specify fps in save after after the file name
    
    """
    ani = animation.FuncAnimation(fig, update, frames=len(t),
                                  fargs=[t, rL_1, rL_2, rS, rS_img, rS_img_all, pS, lines],
                                  blit=True, interval=10)
    # ani.save(outfile, writer="imagemagick", dpi=80)
    ani.save("%s.mp4" % outfile, writer="ffmpeg") 
    return ani

def animate_PSPL(pspl, duration=10, time_steps=300, outfile='pspl_movie.gif'):
    """
    Make an animated GIF of a point-source point-lens event. Animate the photometry
    and the astrometry. 

    Inputs
    ----------
    pspl : model.PSPL object
        The PSPL model to use for plotting.
    duration : float
        The total time to plot, in units of tE.
    
    """
    tmin = pspl.t0 - ((duration / 2.0) * pspl.tE)
    tmax = pspl.t0 + ((duration / 2.0) * pspl.tE)
    t = np.linspace(tmin, tmax, time_steps)

    # Position of source
    rL = pspl.get_lens_astrometry(t)
    rS = pspl.get_astrometry_unlensed(t)
    rS_img = pspl.get_astrometry(t)
    rS_img_all = pspl.get_resolved_astrometry(t)
    pS = pspl.get_photometry(t)

    # Convert arcsec to milli-arcsec:
    rL *= 1e3
    rS *= 1e3
    rS_img *= 1e3
    # Split [N_times, 1, [+, -], 2] into the plus and minus image tracks.
    rS_img_all = [rS_img_all[:, 0, 0] * 1e3, rS_img_all[:, 0, 1] * 1e3]

    plt.close(3)
    plt.figure(3, figsize=(12, 4))
    fig = plt.gcf()

    ax1 = plt.axes([0.08, 0.17, 0.3, 0.78])
    ax2 = plt.axes([0.48, 0.17, 0.3, 0.78])
    plt.subplots_adjust(wspace=0.44, left=0.1)
    
    # creates many different lines
    # Lines: unlensed source, lens1, lens2, lensed source (unresolved), photometry
    # Lines: lensed source image1, image2, image3, image4, image5)
    line1, = ax1.plot(rS[:, 0], rS[:, 1], 'b--', alpha=0.5,
                         label="Source, unlensed")
    line2, = ax1.plot([], 'k*', markersize=6, alpha=0.5,
                          label="Lens")
    line3, = ax1.plot([], 'r-', label='Source, lensed, unresolved')
    line4, = ax2.plot(t - pspl.t0, pS, 'r-')

    ttext = ax2.text(0.98, 0.98, 'Time', fontsize=10,
                          horizontalalignment='right',
                          verticalalignment='top',
                          transform=ax2.transAxes)
                          

    lines = [line1, line2, line3, line4, ttext]
    
    for ii in range(2):
        if ii == 0:
            label = 'Source, lensed images'
        else:
            label = ''
            
        line_tmp, = ax1.plot([], 'r.', markersize=6, alpha=0.5, color='purple',
                                 label=label)
        lines.append(line_tmp)

    ast_lim = np.max(np.abs(np.concatenate([rL, rS, rS_img]).flatten()))
    pho_lim = np.max(pS)
    
    ax1.set_xlabel(r'$\Delta \alpha^*$ (mas)')
    ax1.set_ylabel(r'$\Delta \delta$ (mas)')
    ax1.set_xlim(ast_lim, -ast_lim)
    ax1.set_ylim(-ast_lim, ast_lim)
    ax1.legend(fontsize=8)
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("Brightness (mag)")
    ax2.invert_yaxis()

    # Print out all of the parameters.
    plt.figtext(0.802, 0.8, 'PSPL Model')

    fmt0 = r'M$_L$ = {0:.2f} M$_\\odot$'
    fmt1 = r'R.A. = {0:.5f} deg'
    fmt2 = r'Dec. = {0:.5f} deg'
    fmt3 = r'$\beta$ = {0:.1f} mas'
    fmt4 = r'x$_{{S0}}$ = [{0:.4f}, {1:.4f}] arcsec'
    fmt5 = r'$\mu_L$ = [{0:.2f}, {1:.2f}] mas/yr'
    fmt6 = r'$\mu_S$ = [{0:.2f}, {1:.2f}] mas/yr'
    fmt7 = r'd$_L$ = {0:.0f} pc'
    fmt8 = r'd$_S$ = {0:.0f} pc'
    fmt9 = r'mag$_S$ = {0:.2f} mag'
    fmt10 = r'b$_{{sff}}$ = {0:.3f}'
    dy = 0.05
    plt.figtext(0.805, 0.75-0*dy, fmt0.format(pspl.mL), fontsize=12)
    # plt.figtext(0.805, 0.75-1*dy, fmt1.format(pspl.raL), fontsize=12)
    # plt.figtext(0.805, 0.75-2*dy, fmt2.format(pspl.decL), fontsize=12)
    plt.figtext(0.805, 0.75-3*dy, fmt3.format(pspl.beta), fontsize=12)
    plt.figtext(
        0.805, 0.75-4*dy,
        fmt4.format(pspl.xS0[0, 0], pspl.xS0[0, 1]), fontsize=12)
    plt.figtext(0.805, 0.75-5*dy, fmt5.format(pspl.muL[0], pspl.muL[1]), fontsize=12)
    plt.figtext(0.805, 0.75-6*dy, fmt6.format(pspl.muS[0], pspl.muS[1]), fontsize=12)
    plt.figtext(0.805, 0.75-7*dy, fmt7.format(pspl.dL), fontsize=12)
    plt.figtext(0.805, 0.75-8*dy, fmt8.format(pspl.dS), fontsize=12)
    for ff in range(len(pspl.mag_src)):
        plt.figtext(0.805, 0.75-(9+ff*2)*dy, fmt9.format(pspl.mag_src[ff]), fontsize=12)
        plt.figtext(0.805, 0.75-(10+ff*2)*dy, fmt10.format(pspl.b_sff[ff]), fontsize=12)

    # this function is called at every frame,
    # with i being the number of the frame that it's currently on
    def update(i, t, rL, rS, rS_img, rS_img_all, pS, lines):
        lines[0].set_data(rS[:i+1, 0], rS[:i+1, 1])
        lines[1].set_data([rL[i, 0]], [rL[i, 1]])
        lines[2].set_data(rS_img[:i+1, 0], rS_img[:i+1, 1])
        lines[3].set_data(t[:i+1] - pspl.t0, pS[:i+1])
        lines[4].set_text('time = {0:.0f} days'.format(t[i] - pspl.t0))

        for jj in range(2):
            lines[5+jj].set_data([rS_img_all[jj][i, 0]], [rS_img_all[jj][i, 1]])
        
        return lines
    
    """
    FuncAnimation takes in lots of arguments
    
    fig = background figure
    
    update = function that is called every frame
    
    len(tau) = the number of frames, so now the first argument
    passed into update (i) will be (0,1,2...len(tau))
    
    fargs specifies the other arguments to pass into update
    
    blit being true means that each frame, if there are elements
    of it that don't change from the last frame,
    it won't replot them, so this makes it faster
    
    interval = number of milliseconds between each frame
    alternatively you can specify fps in save after after the file name
    
    """
    ani = animation.FuncAnimation(fig, update, frames=len(t),
                                  fargs=[t, rL, rS, rS_img, rS_img_all, pS, lines],
                                  blit=True, interval=20)
    # ani.save(outfile, writer="imagemagick", dpi=80)
    
    return ani

def _draw_model_class_title(model_obj, x=0.802, y=0.84):
    """
    Draw the concrete model class name on the parameter panel.

    Parameters
    ----------
    model_obj : object
        BAGLE model instance. ``type(model_obj).__name__`` is shown.
    x : float, optional
        Figure x coordinate in figure fraction. Default is 0.802.
    y : float, optional
        Figure y coordinate in figure fraction. Default is 0.84.

    Returns
    -------
    None

    Notes
    -----
    Long ``PhotAstrom`` class names are wrapped onto two lines so they
    fit the right-hand panel.
    """
    name = type(model_obj).__name__

    # Wrap after PhotAstrom / Phot so the title stays in the panel.
    for token in ('_PhotAstrom_', '_Phot_'):
        if token in name:
            cut = name.find(token) + len(token) - 1
            name = name[:cut] + '\n' + name[cut + 1:]
            break

    plt.figtext(
        x, y, name, fontsize=8, fontweight='bold',
        va='top', ha='left',
    )

    return None


def _param_panel_lines(fmt, val):
    """Format one model parameter for the geometry side panel.

    Parameters
    ----------
    fmt : str
        Format string. A two-component vector uses ``{0}`` and ``{1}``.
    val : float or array_like
        Parameter value. ``xS0`` may have shape ``(n_filters, 2)``.

    Returns
    -------
    lines : list of str
        One string per panel row.
    """
    arr = np.asarray(val)

    # Per-filter East/North pairs. A shape (2,) vector is one pair.
    if arr.ndim == 2 and arr.shape[-1] == 2:
        lines = [
            fmt.format(float(row[0]), float(row[1])) for row in arr
        ]
        return lines

    if isinstance(val, (list, np.ndarray)):
        flat = [float(item) for item in arr.astype(float).ravel()]
        return [fmt.format(*flat)]

    return [fmt.format(val)]


def plot_PSBL(psbl, duration=10, time_steps=300, outfile='psbl_geometry.png'):
    """
    Make an animated GIF of a point-source binary-lens event. Animate the photometry
    and the astrometry. 

    Inputs
    ----------
    psbl : model.PSBL object
        The PSBL model to use for plotting.
    duration : float
        The total time to plot, in units of tE.
    
    """
    tmin = psbl.t0 - ((duration / 2.0) * psbl.tE)
    tmax = psbl.t0 + ((duration / 2.0) * psbl.tE)
    t = np.linspace(tmin, tmax, time_steps)

    # Fetch the array of images and amplifications.
    # Calculate only once for speed-ups.
    img, amp = psbl.get_all_arrays(t)
    
    # Position of source
    _xL = psbl.get_resolved_lens_astrometry(t)
    rL_1, rL_2 = _xL[:, 0], _xL[:, 1]
    rS = psbl.get_astrometry_unlensed(t)
    rS_img = psbl.get_astrometry(t, image_arr=img, amp_arr=amp)
    # Drop the single-source axis: [N_times, N_images, 2].
    rS_img_all = psbl.get_resolved_astrometry(t, image_arr=img, amp_arr=amp)[:, 0]
    pS = psbl.get_photometry(t, amp_arr=amp)

    # Convert arcsec to milli-arcsec:
    if psbl.astrometryFlag:
        rL_1 *= 1e3
        rL_2 *= 1e3
        rS *= 1e3
        rS_img *= 1e3
        rS_img_all *= 1e3
        ast_unit = '(mas)'
    else:
        ast_unit = r'($\theta_E$)'

    plt.close(3)
    plt.figure(3, figsize=(12, 4))
    fig = plt.gcf()

    ax1 = plt.axes([0.08, 0.17, 0.3, 0.78])
    ax2 = plt.axes([0.48, 0.17, 0.3, 0.78])
    plt.subplots_adjust(wspace=0.44, left=0.1)
    
    # creates many different lines
    # Lines: unlensed source, lens1, lens2, lensed source (unresolved), photometry
    # Lines: lensed source image1, image2, image3, image4, image5)
    ax1.plot(rS[:, 0], rS[:, 1], 'b--', alpha=0.5,
                         label="Source, unlensed")
    ax1.plot(rL_1[:,0], rL_1[:,1], 'k*', markersize=6, alpha=0.5,
                          label="Lens 1")
    ax1.plot(rL_2[:,0], rL_2[:,1], 'k*', markersize=6, alpha=0.5, color='grey',
                          label="Lens 2")
    ax1.plot(rS_img[:,0], rS_img[:,1], 'r-', label='Source, lensed, unresolved')
    ax2.plot(t - psbl.t0, pS, 'r-')

    for ii in range(5):
        if ii == 0:
            label = 'Source, lensed images'
        else:
            label = ''
            
        ax1.plot(rS_img_all[:, ii, 0], rS_img_all[:, ii, 1], 'r.', 
                 markersize=2, alpha=0.5, color='purple',
                 label=label)

    # Plot the Einstein radius
    if psbl.astrometryFlag:
        thetaE = psbl.thetaE_amp
    else:
        thetaE = 1.0
    circ = plt.Circle((0, 0), thetaE, fill=False, color='black', linestyle='--')
    ax1.add_artist(circ)

    # Plot an arrow to indicate time.
    arr_dx = (rS_img[-1, 0] - rS_img[-2, 0]) * 1e1
    arr_dy = (rS_img[-1, 1] - rS_img[-2, 1]) * 1e1
    time_arrow = ax1.arrow(rS_img[-2, 0], rS_img[-2, 1],
                           arr_dx, arr_dy,
                           color='red', width=0.1)
        
    ast_lim = np.max(np.abs(np.concatenate([rL_1, rL_2, rS, rS_img]).flatten())) * 1.2
    pho_lim = np.max(pS)
    
    ax1.set_xlabel(r'$\Delta \alpha^*$ ' + ast_unit)
    ax1.set_ylabel(r'$\Delta \delta$ ' + ast_unit)
    ax1.set_xlim(ast_lim, -ast_lim)
    ax1.set_ylim(-ast_lim, ast_lim)
    ax1.legend(fontsize=8)
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("Brightness (mag)")
    ax2.invert_yaxis()

    # Concrete class name at the top of the parameter panel.
    _draw_model_class_title(psbl)

    fmt_dict = {'mLp': r'M$_{{L1}}$ = {0:.3f} M$_\\odot$',
                'mLs': r'M$_{{L2}}$ = {0:.3f} M$_\\odot$',
                'sep': r'sep = {0:.4f} arcsec or $\theta_E$',
                'alpha': r'$\alpha$ = {0:.2f} deg',
                'beta': r'$\beta$ = {0:.1f} mas',
                'xS0': r'x$_{{S0}}$ = [{0:.4f}, {1:.4f}] arcsec',
                'muL': r'$\mu_L$ = [{0:.2f}, {1:.2f}] mas/yr',
                'muS': r'$\mu_S$ = [{0:.2f}, {1:.2f}] mas/yr',
                'piE': r'$\pi_E$ = [{0:.2f}, {1:.2f}]',
                'dL': r'd$_L$ = {0:.0f} pc',
                'dS': r'd$_S$ = {0:.0f} pc',
                'mag_src': r'mag$_S$ = ',
                'b_sff': r'b$_{{sff}}$ = ',
                'tE': r't$_E$ = {0:.1f} days',
                'u0': r'u$_0$ = {0:.3f}',
                'q': 'q = {0:.3f}',
                'phi': r'$\alpha$ = {0:.2f} deg'
                }

    if psbl.astrometryFlag:
        print_vars = ['mLp', 'mLs', 'sep', 'alpha', 'beta',
                      'xS0', 'muL', 'muS', 'dL', 'dS',
                      'mag_src', 'b_sff']
    else:
        print_vars = ['tE', 'u0', 'q', 'sep', 'phi',
                      'piE', 'mag_src', 'b_sff']

    dy = 0.05
    row = 0
    for par in print_vars:
        if not hasattr(psbl, par):
            continue
        fmt = fmt_dict[par]
        val = getattr(psbl, par)

        if par == 'mag_src' or par == 'b_sff':
            val = np.atleast_1d(val)
            fmt += '[' + '{:.2f} ' * len(val) + ']'

        for txt in _param_panel_lines(fmt, val):
            plt.figtext(0.805, 0.75 - row * dy, txt, fontsize=12)
            row += 1
        
    plt.show()
    plt.savefig(outfile)

    return

def plot_PSBL_static(psbl, duration=10, time_steps=300,
                     outfile='psbl_geometry_static.png'):
    """
    Make a static plot of a point-source binary-lens event.

    Draw all astrometric trajectories over a time window centered on
    ``t0`` and mark the positions of both lenses, the unlensed source,
    the unresolved lensed source, and all lensed images at ``t0``.
    Photometry is shown in a second panel with the ``t0`` epoch marked.

    Parameters
    ----------
    psbl : bagle.model.PSBL
        The PSBL model to plot. Photometry-only and
        photometry+astrometry models are both supported.
    duration : float, optional
        Total time to plot, in units of ``tE``. The plotted window
        is ``[t0 - duration/2 * tE, t0 + duration/2 * tE]``.
        Default is 10.
    time_steps : int, optional
        Number of time samples used to draw each trajectory.
        The resulting time array has shape ``(time_steps,)``.
        Default is 300.
    outfile : str, optional
        Filename for the saved figure. Default is
        ``'psbl_geometry_static.png'``.

    Returns
    -------
    None
        The figure is saved to ``outfile`` and displayed.

    Notes
    -----
    This is the static counterpart to ``plot_PSBL``. Coordinate
    conventions, plotted objects, and visual style match
    ``plot_PSBL`` where a still frame allows: East (RA) increases
    to the left, North (Dec) increases up, and positions are in
    milliarcsec when ``psbl.astrometryFlag`` is True, otherwise in
    units of ``thetaE``.

    Instantaneous positions at ``t0`` are taken from the trajectory
    sample nearest to ``psbl.t0``. Image tracks that are non-finite
    at that sample are omitted from the snapshot markers. The
    right-hand panel title is ``type(psbl).__name__``.
    """
    # Build a time array centered on t0, in days (MJD).
    tmin = psbl.t0 - ((duration / 2.0) * psbl.tE)
    tmax = psbl.t0 + ((duration / 2.0) * psbl.tE)
    t = np.linspace(tmin, tmax, time_steps)

    # Image positions and magnifications, computed once.
    img, amp = psbl.get_all_arrays(t)

    # Lens, unlensed source, unresolved lensed source, and images.
    _xL = psbl.get_resolved_lens_astrometry(t)
    rL_1, rL_2 = _xL[:, 0], _xL[:, 1]
    rS = psbl.get_astrometry_unlensed(t)
    rS_img = psbl.get_astrometry(t, image_arr=img, amp_arr=amp)
    # Drop the single-source axis: [N_times, N_images, 2].
    rS_img_all = psbl.get_resolved_astrometry(
        t, image_arr=img, amp_arr=amp
    )[:, 0]
    pS = psbl.get_photometry(t, amp_arr=amp)

    # Convert arcsec -> mas for astrometric models.
    if psbl.astrometryFlag:
        rL_1 *= 1e3
        rL_2 *= 1e3
        rS *= 1e3
        rS_img *= 1e3
        rS_img_all *= 1e3
        ast_unit = '(mas)'
    else:
        ast_unit = r'($\theta_E$)'

    # Index of the sample nearest t0, used for snapshot markers.
    t0idx = np.argmin(np.abs(t - psbl.t0))

    # Two-panel figure: astrometry (left) and photometry (right).
    plt.close(3)
    plt.figure(3, figsize=(12, 4))

    ax1 = plt.axes([0.08, 0.17, 0.3, 0.78])
    ax2 = plt.axes([0.48, 0.17, 0.3, 0.78])
    plt.subplots_adjust(wspace=0.44, left=0.1)

    # Full trajectories (same objects and colors as plot_PSBL).
    # Lenses are drawn as lines so the t0 star markers stand out.
    ax1.plot(
        rS[:, 0], rS[:, 1], 'b--', alpha=0.5,
        label="Source, unlensed",
    )
    ax1.plot(
        rL_1[:, 0], rL_1[:, 1], 'k-', alpha=0.5,
        label="Lens 1",
    )
    ax1.plot(
        rL_2[:, 0], rL_2[:, 1], color='grey', alpha=0.5,
        label="Lens 2",
    )
    ax1.plot(
        rS_img[:, 0], rS_img[:, 1], 'r-',
        label='Source, lensed, unresolved',
    )

    # Photometry vs time relative to t0.
    ax2.plot(t - psbl.t0, pS, 'r-')

    # Image trajectories: faint purple, one artist per image.
    n_images = rS_img_all.shape[1]
    for ii in range(n_images):
        if ii == 0:
            label = 'Source, lensed images'
        else:
            label = ''

        ax1.plot(
            rS_img_all[:, ii, 0], rS_img_all[:, ii, 1],
            '.', markersize=2, alpha=0.5, color='purple',
            label=label,
        )

    # Positions of everything at t0, drawn on top of the tracks.
    ax1.plot(
        rS[t0idx, 0], rS[t0idx, 1],
        'bo', markersize=6, zorder=5,
        label='Positions at t0',
    )
    ax1.plot(
        rL_1[t0idx, 0], rL_1[t0idx, 1],
        'k*', markersize=10, zorder=5,
    )
    ax1.plot(
        rL_2[t0idx, 0], rL_2[t0idx, 1],
        '*', color='grey', markersize=10, zorder=5,
    )
    ax1.plot(
        rS_img[t0idx, 0], rS_img[t0idx, 1],
        'ro', markersize=6, zorder=5,
    )

    # Lensed-image positions at t0; skip images that are not real.
    for ii in range(n_images):
        x_ii = rS_img_all[t0idx, ii, 0]
        y_ii = rS_img_all[t0idx, ii, 1]
        if np.isfinite(x_ii) and np.isfinite(y_ii):
            ax1.plot(
                x_ii, y_ii, 'o', color='purple',
                markersize=6, zorder=5,
            )

    # Mark t0 on the light curve (x-axis is t - t0).
    ax2.axvline(0.0, color='k', linestyle='--', alpha=0.5)
    ax2.plot(t[t0idx] - psbl.t0, pS[t0idx], 'ro', zorder=5)

    # Einstein radius around the origin, same as plot_PSBL.
    if psbl.astrometryFlag:
        thetaE = psbl.thetaE_amp
    else:
        thetaE = 1.0

    circ = plt.Circle(
        (0, 0), thetaE, fill=False, color='black',
        linestyle='--',
    )
    ax1.add_artist(circ)

    # Time-direction arrow at the end of the unresolved track.
    arr_dx = (rS_img[-1, 0] - rS_img[-2, 0]) * 1e1
    arr_dy = (rS_img[-1, 1] - rS_img[-2, 1]) * 1e1
    ax1.arrow(
        rS_img[-2, 0], rS_img[-2, 1], arr_dx, arr_dy,
        color='red', width=0.1,
    )

    # Shared astrometric limits; RA increases to the left.
    ast_lim = np.max(
        np.abs(np.concatenate([rL_1, rL_2, rS, rS_img]).flatten())
    ) * 1.2

    ax1.set_xlabel(r'$\Delta \alpha^*$ ' + ast_unit)
    ax1.set_ylabel(r'$\Delta \delta$ ' + ast_unit)
    ax1.set_xlim(ast_lim, -ast_lim)
    ax1.set_ylim(-ast_lim, ast_lim)
    ax1.legend(fontsize=8)
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("Brightness (mag)")
    ax2.invert_yaxis()

    # Concrete class name at the top of the parameter panel.
    _draw_model_class_title(psbl)

    fmt_dict = {
        'mLp': r'M$_{{L1}}$ = {0:.3f} M$_\odot$',
        'mLs': r'M$_{{L2}}$ = {0:.3f} M$_\odot$',
        'sep': r'sep = {0:.4f} arcsec or $\theta_E$',
        'alpha': r'$\alpha$ = {0:.2f} deg',
        'beta': r'$\beta$ = {0:.1f} mas',
        'xS0': r'x$_{{S0}}$ = [{0:.4f}, {1:.4f}] arcsec',
        'muL': r'$\mu_L$ = [{0:.2f}, {1:.2f}] mas/yr',
        'muS': r'$\mu_S$ = [{0:.2f}, {1:.2f}] mas/yr',
        'piE': r'$\pi_E$ = [{0:.2f}, {1:.2f}]',
        'dL': r'd$_L$ = {0:.0f} pc',
        'dS': r'd$_S$ = {0:.0f} pc',
        'mag_src': r'mag$_S$ = ',
        'b_sff': r'b$_{{sff}}$ = ',
        'tE': r't$_E$ = {0:.1f} days',
        'u0': r'u$_0$ = {0:.3f}',
        'q': 'q = {0:.3f}',
        'phi': r'$\alpha$ = {0:.2f} deg',
    }

    if psbl.astrometryFlag:
        print_vars = [
            'mLp', 'mLs', 'sep', 'alpha', 'beta',
            'xS0', 'muL', 'muS', 'dL', 'dS',
            'mag_src', 'b_sff',
        ]
    else:
        print_vars = [
            'tE', 'u0', 'q', 'sep', 'phi',
            'piE', 'mag_src', 'b_sff',
        ]

    dy = 0.05
    row = 0
    for par in print_vars:
        if not hasattr(psbl, par):
            continue
        fmt = fmt_dict[par]
        val = getattr(psbl, par)

        if par == 'mag_src' or par == 'b_sff':
            val = np.atleast_1d(val)
            fmt += '[' + '{:.2f} ' * len(val) + ']'

        for txt in _param_panel_lines(fmt, val):
            plt.figtext(0.805, 0.75 - row * dy, txt, fontsize=12)
            row += 1

    # Save first so the file is written even if show() closes the fig.
    plt.savefig(outfile)
    plt.show()

    return None

def _bsbl_geometry_arrays(bsbl, duration, time_steps):
    """
    Compute BSBL trajectories used by the BSBL plotters.

    Parameters
    ----------
    bsbl : bagle.model.BSBL
        Binary-source binary-lens model.
    duration : float
        Total time window in units of ``tE``, centered on ``t0``.
    time_steps : int
        Number of time samples. The time array has shape
        ``(time_steps,)``.

    Returns
    -------
    data : dict
        Mapping of array names to trajectories. Positions have shape
        ``(time_steps, 2)`` except ``rS_img_all``, which has shape
        ``(time_steps, 2, n_images, 2)``. ``pS`` has shape
        ``(time_steps,)``. ``t0idx`` is the sample nearest ``t0``.

    Notes
    -----
    Astrometric models are converted from arcsec to milliarcsec.
    Photometry-only models stay in units of ``thetaE``.
    """
    # Time window centered on t0, in days (MJD).
    tmin = bsbl.t0 - ((duration / 2.0) * bsbl.tE)
    tmax = bsbl.t0 + ((duration / 2.0) * bsbl.tE)
    t = np.linspace(tmin, tmax, time_steps)

    # Image positions and magnifications, computed once.
    img, amp = bsbl.get_all_arrays(t)

    # Lenses: some BSBL methods return a stacked (2, N, 2) array.
    rL = np.asarray(bsbl.get_resolved_lens_astrometry(t))
    rL_1 = np.array(rL[:, 0], copy=True, dtype=float)
    rL_2 = np.array(rL[:, 1], copy=True, dtype=float)

    # Unlensed source tracks, shape (N_times, 2 sources, 2).
    rS_res = np.array(
        bsbl.get_resolved_source_astrometry_unlensed(t),
        copy=True, dtype=float,
    )
    rS1 = rS_res[:, 0, :]
    rS2 = rS_res[:, 1, :]

    # Unresolved (flux-weighted) lensed centroid, shape (N_times, 2).
    rS_img = np.array(
        bsbl.get_astrometry(t, image_arr=img, amp_arr=amp),
        copy=True, dtype=float,
    )

    # Resolved images, shape (N_times, 2 sources, n_images, 2).
    rS_img_all = np.array(
        bsbl.get_resolved_astrometry(
            t, image_arr=img, amp_arr=amp
        ),
        copy=True, dtype=float,
    )

    # Unresolved light curve, shape (N_times,).
    pS = np.array(
        bsbl.get_photometry(t, amp_arr=amp),
        copy=True, dtype=float,
    )

    # Convert arcsec -> mas for astrometric models.
    if bsbl.astrometryFlag:
        rL_1 *= 1e3
        rL_2 *= 1e3
        rS1 *= 1e3
        rS2 *= 1e3
        rS_img *= 1e3
        rS_img_all *= 1e3
        ast_unit = '(mas)'
        thetaE = bsbl.thetaE_amp
    else:
        ast_unit = r'($\theta_E$)'
        thetaE = 1.0

    # Sample used for the t0 snapshot markers.
    t0idx = int(np.argmin(np.abs(t - bsbl.t0)))

    data = {
        't': t,
        'rL_1': rL_1,
        'rL_2': rL_2,
        'rS1': rS1,
        'rS2': rS2,
        'rS_img': rS_img,
        'rS_img_all': rS_img_all,
        'pS': pS,
        'ast_unit': ast_unit,
        'thetaE': thetaE,
        't0idx': t0idx,
    }

    return data

def _draw_bsbl_param_panel(bsbl):
    """
    Draw the BSBL parameter list on the current figure.

    Parameters
    ----------
    bsbl : bagle.model.BSBL
        Model whose attributes are printed on the right-hand panel.
        The panel title is ``type(bsbl).__name__``.

    Returns
    -------
    None
    """
    _draw_model_class_title(bsbl)

    fmt_dict = {
        'mLp': r'M$_{{L1}}$ = {0:.3f} M$_\odot$',
        'mLs': r'M$_{{L2}}$ = {0:.3f} M$_\odot$',
        'sepL': r'sep$_L$ = {0:.3f} mas',
        'alphaL': r'$\alpha_L$ = {0:.1f} deg',
        'sepS': r'sep$_S$ = {0:.3f} mas',
        'alphaS': r'$\alpha_S$ = {0:.1f} deg',
        'beta': r'$\beta$ = {0:.1f} mas',
        'xS0': r'x$_{{S0}}$ = [{0:.4f}, {1:.4f}] arcsec',
        'muL': r'$\mu_L$ = [{0:.2f}, {1:.2f}] mas/yr',
        'muS': r'$\mu_S$ = [{0:.2f}, {1:.2f}] mas/yr',
        'dL': r'd$_L$ = {0:.0f} pc',
        'dS': r'd$_S$ = {0:.0f} pc',
        'tE': r't$_E$ = {0:.1f} days',
        'u0': r'u$_0$ = {0:.3f}',
        'mag_src_pri': r'mag$_{{S1}}$ = ',
        'mag_src_sec': r'mag$_{{S2}}$ = ',
        'b_sff': r'b$_{{sff}}$ = ',
    }

    # Astrometric models print physical parameters; phot-only is tE.
    if bsbl.astrometryFlag:
        print_vars = [
            'mLp', 'mLs', 'sepL', 'alphaL', 'sepS', 'alphaS',
            'beta', 'muL', 'muS', 'dL', 'dS',
            'mag_src_pri', 'mag_src_sec', 'b_sff',
        ]
    else:
        print_vars = [
            'tE', 'u0', 'sepL', 'sepS',
            'mag_src_pri', 'mag_src_sec', 'b_sff',
        ]

    list_pars = ('mag_src_pri', 'mag_src_sec', 'b_sff')
    dy = 0.045
    row = 0

    for par in print_vars:
        if not hasattr(bsbl, par):
            continue
        if par not in fmt_dict:
            continue

        fmt = fmt_dict[par]
        val = getattr(bsbl, par)

        # Photometric arrays are printed as bracketed lists.
        if par in list_pars:
            val = np.atleast_1d(val)
            fmt += '[' + '{:.2f} ' * len(val) + ']'

        if isinstance(val, (list, np.ndarray)):
            txt = fmt.format(*np.ravel(val))
        else:
            txt = fmt.format(val)

        plt.figtext(
            0.805, 0.75 - row * dy, txt, fontsize=10,
        )
        row += 1

    return None

def plot_BSBL(bsbl, duration=10, time_steps=300,
              outfile='bsbl_movie'):
    """
    Make an animated plot of a binary-source binary-lens event.

    Animate the photometry and the astrometry. Both unlensed source
    tracks grow with time, lens and image positions are shown at the
    current frame, and the unresolved lensed centroid is drawn as a
    growing red track.

    Parameters
    ----------
    bsbl : bagle.model.BSBL
        The BSBL model to plot. Photometry-only and
        photometry+astrometry models are both supported.
    duration : float, optional
        Total time to plot, in units of ``tE``. The plotted window
        is ``[t0 - duration/2 * tE, t0 + duration/2 * tE]``.
        Default is 10.
    time_steps : int, optional
        Number of animation frames / time samples. The time array
        has shape ``(time_steps,)``. Default is 300.
    outfile : str, optional
        Basename or path for the saved movie. A ``.mp4`` suffix is
        appended if missing. Default is ``'bsbl_movie'``.

    Returns
    -------
    None
        The animation is written to ``outfile``.

    Notes
    -----
    Layout, coordinates, and colors follow ``plot_PSBL`` /
    ``animate_PSBL``, with extra artists for the second source and
    its lensed images. East (RA) increases to the left. Positions
    are in milliarcsec when ``bsbl.astrometryFlag`` is True,
    otherwise in units of ``thetaE``. The right-hand panel title is
    ``type(bsbl).__name__``.
    """
    data = _bsbl_geometry_arrays(bsbl, duration, time_steps)
    t = data['t']
    rL_1 = data['rL_1']
    rL_2 = data['rL_2']
    rS1 = data['rS1']
    rS2 = data['rS2']
    rS_img = data['rS_img']
    rS_img_all = data['rS_img_all']
    pS = data['pS']
    ast_unit = data['ast_unit']
    thetaE = data['thetaE']

    n_images = rS_img_all.shape[2]
    img_colors = ['purple', 'hotpink']

    # Two-panel figure: astrometry (left) and photometry (right).
    plt.close(4)
    fig = plt.figure(4, figsize=(12, 4))
    ax1 = plt.axes([0.08, 0.17, 0.3, 0.78])
    ax2 = plt.axes([0.48, 0.17, 0.3, 0.78])
    plt.subplots_adjust(wspace=0.44, left=0.1)

    # Growing tracks and instantaneous markers, same roles as
    # animate_PSBL plus a second source.
    line_s1, = ax1.plot(
        [], [], 'b--', alpha=0.5,
        label='Source 1, unlensed',
    )
    line_s2, = ax1.plot(
        [], [], linestyle='--', color='deepskyblue',
        alpha=0.5, label='Source 2, unlensed',
    )
    line_l1, = ax1.plot(
        [], [], 'k*', markersize=6, alpha=0.8,
        label='Lens 1',
    )
    line_l2, = ax1.plot(
        [], [], '*', color='grey', markersize=6,
        alpha=0.8, label='Lens 2',
    )
    line_unres, = ax1.plot(
        [], [], 'r-',
        label='Sources, lensed, unresolved',
    )
    line_phot, = ax2.plot([], [], 'r-')

    ttext = ax2.text(
        0.98, 0.98, 'Time', fontsize=10,
        horizontalalignment='right',
        verticalalignment='top',
        transform=ax2.transAxes,
    )

    artists = [
        line_s1, line_s2, line_l1, line_l2,
        line_unres, line_phot, ttext,
    ]

    # Instantaneous image markers: source 1 then source 2.
    for ss in range(2):
        for ii in range(n_images):
            if ii == 0:
                label = (
                    'Source {0:d}, lensed images'.format(ss + 1)
                )
            else:
                label = ''
            line_tmp, = ax1.plot(
                [], [], '.', markersize=6, alpha=0.7,
                color=img_colors[ss], label=label,
            )
            artists.append(line_tmp)

    # Einstein radius around the origin.
    circ = plt.Circle(
        (0, 0), thetaE, fill=False, color='black',
        linestyle='--',
    )
    ax1.add_artist(circ)

    ast_lim = np.max(
        np.abs(
            np.concatenate(
                [rL_1, rL_2, rS1, rS2, rS_img]
            ).flatten()
        )
    ) * 1.2

    ax1.set_xlabel(r'$\Delta \alpha^*$ ' + ast_unit)
    ax1.set_ylabel(r'$\Delta \delta$ ' + ast_unit)
    ax1.set_xlim(ast_lim, -ast_lim)
    ax1.set_ylim(-ast_lim, ast_lim)
    ax1.legend(fontsize=7)
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("Brightness (mag)")
    ax2.set_xlim(t[0] - bsbl.t0, t[-1] - bsbl.t0)
    ax2.set_ylim(np.nanmax(pS) + 0.05, np.nanmin(pS) - 0.05)

    _draw_bsbl_param_panel(bsbl)

    def update(i):
        # Grow the unlensed source tracks and unresolved centroid.
        line_s1.set_data(rS1[:i + 1, 0], rS1[:i + 1, 1])
        line_s2.set_data(rS2[:i + 1, 0], rS2[:i + 1, 1])
        line_l1.set_data([rL_1[i, 0]], [rL_1[i, 1]])
        line_l2.set_data([rL_2[i, 0]], [rL_2[i, 1]])
        line_unres.set_data(
            rS_img[:i + 1, 0], rS_img[:i + 1, 1],
        )
        line_phot.set_data(t[:i + 1] - bsbl.t0, pS[:i + 1])
        ttext.set_text(
            'time = {0:.0f} days'.format(t[i] - bsbl.t0)
        )

        # Instantaneous image positions for both sources.
        n_base = 7
        for ss in range(2):
            for jj in range(n_images):
                x_jj = rS_img_all[i, ss, jj, 0]
                y_jj = rS_img_all[i, ss, jj, 1]
                k = n_base + ss * n_images + jj
                if np.isfinite(x_jj) and np.isfinite(y_jj):
                    artists[k].set_data([x_jj], [y_jj])
                else:
                    artists[k].set_data([], [])

        return artists

    ani = animation.FuncAnimation(
        fig, update, frames=len(t), blit=True, interval=10,
    )

    # Save an mp4, matching animate_PSBL.
    movie_path = outfile
    if not movie_path.endswith('.mp4'):
        movie_path = movie_path + '.mp4'
    ani.save(movie_path, writer='ffmpeg')

    return None

def plot_BSBL_static(bsbl, duration=10, time_steps=300,
                     outfile='bsbl_geometry_static.png'):
    """
    Make a static plot of a binary-source binary-lens event.

    Draw all astrometric trajectories over a time window centered on
    ``t0`` and mark the positions of both lenses, both unlensed
    sources, the unresolved lensed centroid, and all lensed images
    at ``t0``. Photometry is shown in a second panel with the ``t0``
    epoch marked.

    Parameters
    ----------
    bsbl : bagle.model.BSBL
        The BSBL model to plot. Photometry-only and
        photometry+astrometry models are both supported.
    duration : float, optional
        Total time to plot, in units of ``tE``. The plotted window
        is ``[t0 - duration/2 * tE, t0 + duration/2 * tE]``.
        Default is 10.
    time_steps : int, optional
        Number of time samples used to draw each trajectory.
        The resulting time array has shape ``(time_steps,)``.
        Default is 300.
    outfile : str, optional
        Filename for the saved figure. Default is
        ``'bsbl_geometry_static.png'``.

    Returns
    -------
    None
        The figure is saved to ``outfile`` and displayed.

    Notes
    -----
    This is the static counterpart to ``plot_BSBL``. Coordinate
    conventions match ``plot_PSBL_static``: East (RA) increases to
    the left, North (Dec) increases up, and positions are in
    milliarcsec when ``bsbl.astrometryFlag`` is True, otherwise in
    units of ``thetaE``. The second source and its images are drawn
    in cyan / hotpink so they stay distinct from the primary.

    Instantaneous positions at ``t0`` are taken from the trajectory
    sample nearest to ``bsbl.t0``. Image tracks that are non-finite
    at that sample are omitted from the snapshot markers. The
    right-hand panel title is ``type(bsbl).__name__``.
    """
    data = _bsbl_geometry_arrays(bsbl, duration, time_steps)
    t = data['t']
    rL_1 = data['rL_1']
    rL_2 = data['rL_2']
    rS1 = data['rS1']
    rS2 = data['rS2']
    rS_img = data['rS_img']
    rS_img_all = data['rS_img_all']
    pS = data['pS']
    ast_unit = data['ast_unit']
    thetaE = data['thetaE']
    t0idx = data['t0idx']

    n_images = rS_img_all.shape[2]
    img_colors = ['purple', 'hotpink']

    # Two-panel figure: astrometry (left) and photometry (right).
    plt.close(4)
    plt.figure(4, figsize=(12, 4))
    ax1 = plt.axes([0.08, 0.17, 0.3, 0.78])
    ax2 = plt.axes([0.48, 0.17, 0.3, 0.78])
    plt.subplots_adjust(wspace=0.44, left=0.1)

    # Full trajectories for both sources and both lenses.
    ax1.plot(
        rS1[:, 0], rS1[:, 1], 'b--', alpha=0.5,
        label='Source 1, unlensed',
    )
    ax1.plot(
        rS2[:, 0], rS2[:, 1], linestyle='--',
        color='deepskyblue', alpha=0.5,
        label='Source 2, unlensed',
    )
    ax1.plot(
        rL_1[:, 0], rL_1[:, 1], 'k-', alpha=0.5,
        label='Lens 1',
    )
    ax1.plot(
        rL_2[:, 0], rL_2[:, 1], color='grey', alpha=0.5,
        label='Lens 2',
    )
    ax1.plot(
        rS_img[:, 0], rS_img[:, 1], 'r-',
        label='Sources, lensed, unresolved',
    )

    # Photometry vs time relative to t0.
    ax2.plot(t - bsbl.t0, pS, 'r-')

    # Image trajectories: one color per source.
    for ss in range(2):
        for ii in range(n_images):
            if ii == 0:
                label = (
                    'Source {0:d}, lensed images'.format(ss + 1)
                )
            else:
                label = ''
            ax1.plot(
                rS_img_all[:, ss, ii, 0],
                rS_img_all[:, ss, ii, 1],
                '.', markersize=2, alpha=0.5,
                color=img_colors[ss], label=label,
            )

    # Positions of everything at t0, drawn on top of the tracks.
    ax1.plot(
        rS1[t0idx, 0], rS1[t0idx, 1],
        'bo', markersize=6, zorder=5,
        label='Positions at t0',
    )
    ax1.plot(
        rS2[t0idx, 0], rS2[t0idx, 1],
        'o', color='deepskyblue', markersize=6, zorder=5,
    )
    ax1.plot(
        rL_1[t0idx, 0], rL_1[t0idx, 1],
        'k*', markersize=10, zorder=5,
    )
    ax1.plot(
        rL_2[t0idx, 0], rL_2[t0idx, 1],
        '*', color='grey', markersize=10, zorder=5,
    )
    ax1.plot(
        rS_img[t0idx, 0], rS_img[t0idx, 1],
        'ro', markersize=6, zorder=5,
    )

    # Lensed-image positions at t0; skip images that are not real.
    for ss in range(2):
        for ii in range(n_images):
            x_ii = rS_img_all[t0idx, ss, ii, 0]
            y_ii = rS_img_all[t0idx, ss, ii, 1]
            if np.isfinite(x_ii) and np.isfinite(y_ii):
                ax1.plot(
                    x_ii, y_ii, 'o', color=img_colors[ss],
                    markersize=6, zorder=5,
                )

    # Mark t0 on the light curve (x-axis is t - t0).
    ax2.axvline(0.0, color='k', linestyle='--', alpha=0.5)
    ax2.plot(t[t0idx] - bsbl.t0, pS[t0idx], 'ro', zorder=5)

    # Einstein radius around the origin.
    circ = plt.Circle(
        (0, 0), thetaE, fill=False, color='black',
        linestyle='--',
    )
    ax1.add_artist(circ)

    # Time-direction arrow at the end of the unresolved track.
    arr_dx = (rS_img[-1, 0] - rS_img[-2, 0]) * 1e1
    arr_dy = (rS_img[-1, 1] - rS_img[-2, 1]) * 1e1
    ax1.arrow(
        rS_img[-2, 0], rS_img[-2, 1], arr_dx, arr_dy,
        color='red', width=0.1,
    )

    # Shared astrometric limits; RA increases to the left.
    ast_lim = np.max(
        np.abs(
            np.concatenate(
                [rL_1, rL_2, rS1, rS2, rS_img]
            ).flatten()
        )
    ) * 1.2

    ax1.set_xlabel(r'$\Delta \alpha^*$ ' + ast_unit)
    ax1.set_ylabel(r'$\Delta \delta$ ' + ast_unit)
    ax1.set_xlim(ast_lim, -ast_lim)
    ax1.set_ylim(-ast_lim, ast_lim)
    ax1.legend(fontsize=7)
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("Brightness (mag)")
    ax2.invert_yaxis()

    _draw_bsbl_param_panel(bsbl)

    # Save first so the file is written even if show() closes the fig.
    plt.savefig(outfile)
    plt.show()

    return None

def _bspl_geometry_arrays(bspl, duration, time_steps):
    """
    Compute BSPL trajectories used by ``plot_BSPL_static``.

    Parameters
    ----------
    bspl : bagle.model.BSPL
        Binary-source point-lens model.
    duration : float
        Total time window in units of ``tE``, centered on ``t0``.
    time_steps : int
        Number of time samples. The time array has shape
        ``(time_steps,)``.

    Returns
    -------
    data : dict
        Mapping of array names to trajectories. ``rL``, ``rS1``,
        ``rS2``, and ``rS_img`` have shape ``(time_steps, 2)``.
        ``rS_img_all`` has shape ``(time_steps, 2, n_images, 2)``.
        ``pS`` has shape ``(time_steps,)``. ``t0idx`` is the sample
        nearest ``t0``.

    Notes
    -----
    Astrometric models are converted from arcsec to milliarcsec.
    Photometry-only models stay in units of ``thetaE``.
    """
    # Time window centered on t0, in days (MJD).
    tmin = bspl.t0 - ((duration / 2.0) * bspl.tE)
    tmax = bspl.t0 + ((duration / 2.0) * bspl.tE)
    t = np.linspace(tmin, tmax, time_steps)

    # Single point lens, shape (N_times, 2).
    rL = np.array(bspl.get_lens_astrometry(t), copy=True, dtype=float)

    # Unlensed source tracks, shape (N_times, 2 sources, 2).
    rS_res = np.array(
        bspl.get_resolved_source_astrometry_unlensed(t),
        copy=True, dtype=float,
    )
    rS1 = rS_res[:, 0, :]
    rS2 = rS_res[:, 1, :]

    # Unresolved (flux-weighted) lensed centroid, shape (N_times, 2).
    rS_img = np.array(bspl.get_astrometry(t), copy=True, dtype=float)

    # Resolved images, shape (N_times, 2 sources, n_images, 2).
    rS_img_all = np.array(
        bspl.get_resolved_astrometry(t), copy=True, dtype=float,
    )

    # Unresolved light curve, shape (N_times,).
    pS = np.array(bspl.get_photometry(t), copy=True, dtype=float)

    # Convert arcsec -> mas for astrometric models.
    if bspl.astrometryFlag:
        rL *= 1e3
        rS1 *= 1e3
        rS2 *= 1e3
        rS_img *= 1e3
        rS_img_all *= 1e3
        ast_unit = '(mas)'
        thetaE = bspl.thetaE_amp
    else:
        ast_unit = r'($\theta_E$)'
        thetaE = 1.0

    t0idx = int(np.argmin(np.abs(t - bspl.t0)))

    data = {
        't': t,
        'rL': rL,
        'rS1': rS1,
        'rS2': rS2,
        'rS_img': rS_img,
        'rS_img_all': rS_img_all,
        'pS': pS,
        'ast_unit': ast_unit,
        'thetaE': thetaE,
        't0idx': t0idx,
    }

    return data


def _draw_bspl_param_panel(bspl):
    """
    Draw the BSPL parameter list on the current figure.

    Parameters
    ----------
    bspl : bagle.model.BSPL
        Model whose attributes are printed on the right-hand panel.
        The panel title is ``type(bspl).__name__``.

    Returns
    -------
    None
    """
    _draw_model_class_title(bspl)

    fmt_dict = {
        'mL': r'M$_L$ = {0:.3f} M$_\odot$',
        'sep': r'sep$_S$ = {0:.3f} mas',
        'alpha': r'$\alpha_S$ = {0:.1f} deg',
        'beta': r'$\beta$ = {0:.1f} mas',
        'xS0': r'x$_{{S0}}$ = [{0:.4f}, {1:.4f}] arcsec',
        'muL': r'$\mu_L$ = [{0:.2f}, {1:.2f}] mas/yr',
        'muS': r'$\mu_S$ = [{0:.2f}, {1:.2f}] mas/yr',
        'dL': r'd$_L$ = {0:.0f} pc',
        'dS': r'd$_S$ = {0:.0f} pc',
        'tE': r't$_E$ = {0:.1f} days',
        'u0': r'u$_0$ = {0:.3f}',
        'mag_src_pri': r'mag$_{{S1}}$ = ',
        'mag_src_sec': r'mag$_{{S2}}$ = ',
        'b_sff': r'b$_{{sff}}$ = ',
    }

    if bspl.astrometryFlag:
        print_vars = [
            'mL', 'sep', 'alpha', 'beta',
            'muL', 'muS', 'dL', 'dS',
            'mag_src_pri', 'mag_src_sec', 'b_sff',
        ]
    else:
        print_vars = [
            'tE', 'u0', 'sep',
            'mag_src_pri', 'mag_src_sec', 'b_sff',
        ]

    list_pars = ('mag_src_pri', 'mag_src_sec', 'b_sff')
    dy = 0.045
    row = 0

    for par in print_vars:
        if not hasattr(bspl, par):
            continue
        if par not in fmt_dict:
            continue

        fmt = fmt_dict[par]
        val = getattr(bspl, par)

        if par in list_pars:
            val = np.atleast_1d(val)
            fmt += '[' + '{:.2f} ' * len(val) + ']'

        if isinstance(val, (list, np.ndarray)):
            txt = fmt.format(*np.ravel(val))
        else:
            txt = fmt.format(val)

        plt.figtext(
            0.805, 0.75 - row * dy, txt, fontsize=10,
        )
        row += 1

    return None


def plot_BSPL_static(bspl, duration=10, time_steps=300,
                     outfile='bspl_geometry_static.png'):
    """
    Make a static plot of a binary-source point-lens event.

    Draw all astrometric trajectories over a time window centered on
    ``t0`` and mark the positions of the lens, both unlensed sources,
    the unresolved lensed centroid, and all lensed images at ``t0``.
    Photometry is shown in a second panel with the ``t0`` epoch marked.

    Parameters
    ----------
    bspl : bagle.model.BSPL
        The BSPL model to plot. Photometry-only and
        photometry+astrometry models are both supported.
    duration : float, optional
        Total time to plot, in units of ``tE``. The plotted window
        is ``[t0 - duration/2 * tE, t0 + duration/2 * tE]``.
        Default is 10.
    time_steps : int, optional
        Number of time samples used to draw each trajectory.
        The resulting time array has shape ``(time_steps,)``.
        Default is 300.
    outfile : str, optional
        Filename for the saved figure. Default is
        ``'bspl_geometry_static.png'``.

    Returns
    -------
    None
        The figure is saved to ``outfile`` and displayed.

    Notes
    -----
    Coordinate conventions match ``plot_PSBL_static``: East (RA)
    increases to the left, North (Dec) increases up, and positions
    are in milliarcsec when ``bspl.astrometryFlag`` is True,
    otherwise in units of ``thetaE``. The second source and its
    images are drawn in cyan / hotpink so they stay distinct from
    the primary.

    Instantaneous positions at ``t0`` are taken from the trajectory
    sample nearest to ``bspl.t0``. Image tracks that are non-finite
    at that sample are omitted from the snapshot markers. The
    right-hand panel title is ``type(bspl).__name__``.
    """
    data = _bspl_geometry_arrays(bspl, duration, time_steps)
    t = data['t']
    rL = data['rL']
    rS1 = data['rS1']
    rS2 = data['rS2']
    rS_img = data['rS_img']
    rS_img_all = data['rS_img_all']
    pS = data['pS']
    ast_unit = data['ast_unit']
    thetaE = data['thetaE']
    t0idx = data['t0idx']

    n_images = rS_img_all.shape[2]
    img_colors = ['purple', 'hotpink']

    # Two-panel figure: astrometry (left) and photometry (right).
    plt.close(5)
    plt.figure(5, figsize=(12, 4))
    ax1 = plt.axes([0.08, 0.17, 0.3, 0.78])
    ax2 = plt.axes([0.48, 0.17, 0.3, 0.78])
    plt.subplots_adjust(wspace=0.44, left=0.1)

    # Full trajectories: two sources, one lens.
    ax1.plot(
        rS1[:, 0], rS1[:, 1], 'b--', alpha=0.5,
        label='Source 1, unlensed',
    )
    ax1.plot(
        rS2[:, 0], rS2[:, 1], linestyle='--',
        color='deepskyblue', alpha=0.5,
        label='Source 2, unlensed',
    )
    ax1.plot(
        rL[:, 0], rL[:, 1], 'k-', alpha=0.5,
        label='Lens',
    )
    ax1.plot(
        rS_img[:, 0], rS_img[:, 1], 'r-',
        label='Sources, lensed, unresolved',
    )

    # Photometry vs time relative to t0.
    ax2.plot(t - bspl.t0, pS, 'r-')

    # Image trajectories: one color per source.
    for ss in range(2):
        for ii in range(n_images):
            if ii == 0:
                label = (
                    'Source {0:d}, lensed images'.format(ss + 1)
                )
            else:
                label = ''
            ax1.plot(
                rS_img_all[:, ss, ii, 0],
                rS_img_all[:, ss, ii, 1],
                '.', markersize=2, alpha=0.5,
                color=img_colors[ss], label=label,
            )

    # Positions of everything at t0, drawn on top of the tracks.
    ax1.plot(
        rS1[t0idx, 0], rS1[t0idx, 1],
        'bo', markersize=6, zorder=5,
        label='Positions at t0',
    )
    ax1.plot(
        rS2[t0idx, 0], rS2[t0idx, 1],
        'o', color='deepskyblue', markersize=6, zorder=5,
    )
    ax1.plot(
        rL[t0idx, 0], rL[t0idx, 1],
        'k*', markersize=10, zorder=5,
    )
    ax1.plot(
        rS_img[t0idx, 0], rS_img[t0idx, 1],
        'ro', markersize=6, zorder=5,
    )

    # Lensed-image positions at t0; skip images that are not real.
    for ss in range(2):
        for ii in range(n_images):
            x_ii = rS_img_all[t0idx, ss, ii, 0]
            y_ii = rS_img_all[t0idx, ss, ii, 1]
            if np.isfinite(x_ii) and np.isfinite(y_ii):
                ax1.plot(
                    x_ii, y_ii, 'o', color=img_colors[ss],
                    markersize=6, zorder=5,
                )

    # Mark t0 on the light curve (x-axis is t - t0).
    ax2.axvline(0.0, color='k', linestyle='--', alpha=0.5)
    ax2.plot(t[t0idx] - bspl.t0, pS[t0idx], 'ro', zorder=5)

    circ = plt.Circle(
        (0, 0), thetaE, fill=False, color='black',
        linestyle='--',
    )
    ax1.add_artist(circ)

    # Time-direction arrow at the end of the unresolved track.
    arr_dx = (rS_img[-1, 0] - rS_img[-2, 0]) * 1e1
    arr_dy = (rS_img[-1, 1] - rS_img[-2, 1]) * 1e1
    ax1.arrow(
        rS_img[-2, 0], rS_img[-2, 1], arr_dx, arr_dy,
        color='red', width=0.1,
    )

    # Shared astrometric limits; RA increases to the left.
    ast_lim = np.max(
        np.abs(np.concatenate([rL, rS1, rS2, rS_img]).flatten())
    ) * 1.2

    ax1.set_xlabel(r'$\Delta \alpha^*$ ' + ast_unit)
    ax1.set_ylabel(r'$\Delta \delta$ ' + ast_unit)
    ax1.set_xlim(ast_lim, -ast_lim)
    ax1.set_ylim(-ast_lim, ast_lim)
    ax1.legend(fontsize=7)
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("Brightness (mag)")
    ax2.invert_yaxis()

    _draw_bspl_param_panel(bspl)

    # Save first so the file is written even if show() closes the fig.
    plt.savefig(outfile)
    plt.show()

    return None

def plot_critical_curves(critical_curves, thetaE_amp = None, ax = None, show = True):
    """
    Plots critical_curves

    Parameters
    ----------
    critical_curves : np.array
        critical_curve object in units of thetaE generated with get_critical_curves method.

    thetaE_amp : float or None, optional
        thetaE amplitude. If provided, plot will be in mas, if not, plot will be in thetaE.
        Default is None.

    ax : matplotlib Axes object or None, optional
        Axes provided if you would like this to be in a subplot, if not a new figure will be generated.
        Default is None.

    show : bool
        Shows plot or not.
        Default is True.
    """
    if ax is None:
        fig, ax = plt.subplots(1,1)

    # Plot in units of mas
    if thetaE_amp is not None:
        ax.scatter(np.real(critical_curves)*thetaE_amp, np.imag(critical_curves)*thetaE_amp, s = 1, label = 'Critical Curves')
    # Plot in units of thetaE
    else:
        ax.scatter(np.real(critical_curves), np.imag(critical_curves), s = 1, label = 'Critical Curves')

    if show:
        plt.show()

    return ax

def plot_caustics(caustics, thetaE_amp = None, ax = None, show = True):
    """
    Plots caustics

    Parameters
    ----------
    caustics : np.array
    caustics object in units of thetaE generated with get_caustics method.

    thetaE_amp : float or None, optional
        thetaE amplitude. If provided, plot will be in mas, if not, plot will be in thetaE.
        Default is None.

    ax : matplotlib Axes object or None, optional
        Axes provided if you would like this to be in a subplot, if not a new figure will be generated.
        Default is None.

    show : bool
        Shows plot or not.
        Default is True.

    Returns
    -------
    ax : matplotlib Axes object
    """
    if ax is None:
        fig, ax = plt.subplots(1,1)

    # Plot in units of mas
    if thetaE_amp is not None:
        ax.scatter(np.real(caustics)*thetaE_amp, np.imag(caustics)*thetaE_amp, s = 1, label = 'Caustics')
    # Plot in units of thetaE
    else:
        ax.scatter(np.real(caustics), np.imag(caustics), s = 1, label = 'Caustics')

    if show:
        plt.show()

    return ax


def gen_and_plot_caustics_and_critical_curves(
        mmodel, caustic_time='t0', show=True, plot_caus=True, plot_cc=True,
        plot_source_trajectory=True, min_t_trajectory_plot='default',
        max_t_trajectory_plot='default', N_pts=400, plot_lenses=True):
    """
    Generates and plots caustics, critical curves, unlensed source trajectory,
    and the lens positions at ``caustic_time``.

    Parameters
    ----------
    mmodel : BAGLE model object
        PSBL or BSBL BAGLE model object

    caustic_time : float or 't0', optional
        Time to plot the caustics and critical curves.
        If 't0' it will plot it at mmodel.t0 time.
        Default is 't0'

    show : bool, optional
        Runs plt.show() if true.
        Default is True.

    plot_caus : bool, optional
        Plots caustics if true.
        Default is True.

    plot_cc : bool, optional
        Plots critical curves if true.
        Default is True.

    plot_source_trajectory : bool, optional
        Plots unlensed source trajectory if true.
        Default is True.

    min_t_trajectory_plot : float or 'default', optional
        Minimum time for unlensed source trajectory plot.
        When 'default' plots t0 - tE as minimum.
        Default is 'default'.

    max_t_trajectory_plot : float or 'default', optional
        Maximum time for unlensed source trajectory plot.
        When 'default' plots t0 + tE as maximum.
        Default is 'default'.
    N_pts : int, optional
        Samples along the critical curve / caustic.
    plot_lenses : bool, optional
        Mark each lens at ``caustic_time`` (mas for PhotAstrom, Einstein
        radii for phot-only). Default is True.

    Returns
    -------
    ax : matplotlib Axes object
    """
    
    if (not plot_caus) and (not plot_cc):
        raise Exception(
            'Must plot either caustics or critical curves or both')

    if caustic_time == 't0':
        caustic_time = mmodel.t0

    t_c = np.atleast_1d(np.asarray(caustic_time, dtype=float))
    critical_curves = mmodel.get_critical_curves(t_c, N_pts=N_pts)
    caustics = mmodel.get_caustics(t_c, N_pts=N_pts)
    thetaE_amp = _model_thetaE_plot(mmodel)

    fig, ax = plt.subplots(1, 1)

    if plot_cc:
        plot_critical_curves(
            critical_curves, ax=ax, thetaE_amp=thetaE_amp, show=False)

    if plot_caus:
        plot_caustics(caustics, ax=ax, thetaE_amp=thetaE_amp, show=False)

    if plot_source_trajectory:
        if min_t_trajectory_plot == 'default':
            min_t_trajectory_plot = mmodel.t0 - mmodel.tE
        if max_t_trajectory_plot == 'default':
            max_t_trajectory_plot = mmodel.t0 + mmodel.tE
        times = np.linspace(
            min_t_trajectory_plot, max_t_trajectory_plot, 200)

        # PhotAstrom: sky arcsec -> mas. Phot-only: Einstein radii.
        if _model_is_photastrom(mmodel) and hasattr(
                mmodel, 'get_source_astrometry_unlensed'):
            xS = np.asarray(
                mmodel.get_source_astrometry_unlensed(times), dtype=float)
            ax.plot(xS[:, 0] * 1e3, xS[:, 1] * 1e3, color='green',
                    label='Unlensed source')
        else:
            u = np.asarray(mmodel.get_u(times), dtype=float)
            if u.ndim == 3:
                u = u[:, 0, :]
            ax.plot(u[:, 0], u[:, 1], color='green',
                    label='Unlensed source')

    if plot_lenses:
        # Lenses at the caustic epoch, in the same frame as the curves.
        zs, _masses = _resolved_lens_complex(mmodel, t_c)
        scale = 1e3 if thetaE_amp is not None else 1.0
        lens_colors = ['k', '0.45', 'C3']
        for i, z in enumerate(zs):
            ax.plot(np.real(z) * scale, np.imag(z) * scale, marker='*',
                    ls='none', ms=13, mec='w', mew=0.6,
                    color=lens_colors[i % len(lens_colors)],
                    label=f'Lens {i + 1}', zorder=5)

    ax.invert_xaxis()
    ax.set_aspect('equal')
    if thetaE_amp is not None:
        ax.set_xlabel(r'$\Delta\alpha^*$ (mas)')
        ax.set_ylabel(r'$\Delta\delta$ (mas)')
    else:
        ax.set_xlabel(r'East ($\theta_E$)')
        ax.set_ylabel(r'North ($\theta_E$)')
    ax.legend(fontsize=10)
    if show:
        plt.show()

    return ax

    
    
def all_plots(event, t, img, amp):
    """
    Get the photometry, centroid shift and astrometric shift plots for PSBL/BSBL events.

    Inputs
    ----------
    event : model.PSBL/model.BSBL object
        The PSBL/BSBL model to use for plotting.
    duration: float
        The total time to plot, in units of tE.
    
    """
    
    fig, ax = plt.subplots(3, 1, figsize=(25,40))
    
    centroid = event.get_centroid_shift(t) 
    if bsbl.parallaxFlag:
        ax[0].plot(t-event.t0, event.get_photometry(t, amp_arr=amp), linewidth = 4, color = 'deepskyblue')
        ax[0].set_xlabel('dt')
        ax[0].set_ylabel('Amplification')
        ax[0].set_title('Photometric Shift (Parallax)')
        ax[0].invert_yaxis()
        #ax[0].set_xlim(-500, 500)
        
        ax[1].plot(centroid[:,0], centroid[:,1], linewidth = 4, color = 'purple')
        ax[1].set_xlabel('RA (arcsec)')
        ax[1].set_ylabel('Dec (arcsec)')
        ax[1].set_title('Centroid Shift (Parallax)')
        ax[1].axis('equal')
        
        ax[2].plot(t-event.t0, np.linalg.norm(centroid, axis=1), linewidth = 4, color = 'purple')
        ax[2].set_xlabel('dt')
        ax[2].set_ylabel('Astrometric Shift (arcsec)')
        ax[2].set_title('Astrometric Shift (Parallax)')
        
        #ax[2].set_xlim(-5000, 5000)
        plt.show()


def plot_bsbl(bsbl, zoom, duration = 1000, time_steps=50000, caustic_finder = 'off', default = 0):
    """
    Get the source and lens trajectories for a BSBL event. 

    Inputs
    ----------
    event : model.BSBL object
        The BSBL model to use for plotting.
    duration: float
        The total time to plot, in units of tE.
    
    """

    fig, ax = plt.subplots(figsize=(30,25))
    lim = zoom
    
    plt.gca().set_xlim(lim, -lim)
    plt.gca().set_ylim(-lim, lim)
    
    tmin = bsbl.t0 - (duration/2 * bsbl.tE)
    tmax = bsbl.t0 + (duration/2 * bsbl.tE)
    
    t = np.linspace(tmin, tmax, time_steps)
    img, amp = bsbl.get_all_arrays(t)

    
    _xL = bsbl.get_resolved_lens_astrometry(t)
    lens1, lens2 = _xL[:, 0], _xL[:, 1]

    xS_resolved = bsbl.get_resolved_astrometry(t, image_arr = img)
    print(xS_resolved.shape)
    img_pri = xS_resolved[:, 0, :, :] 
    img_sec = xS_resolved[:, 1, :, :] 


    source_unlensed = bsbl.get_resolved_source_astrometry_unlensed(t)

    srce_pos_primary =source_unlensed[:, 0, :]
    srce_pos_secondary = source_unlensed[:, 1, :] 
    
    
    x = srce_pos_primary[:, 0]
    y = srce_pos_primary[:, 1]
    x2 = srce_pos_secondary[:, 0]
    y2 = srce_pos_secondary[:, 1]
    

    phot = bsbl.get_photometry(t, amp_arr=amp)
    
    plt.plot(x, y, label = 'Primary Source Position', linewidth = 4, color = 'green')
    plt.plot(x2, y2, label = 'Secondary Source Position', linewidth = 4, color='hotpink')

    if bsbl.muL[0] ==0 and bsbl.muL[1] ==0:
        plt.plot(lens1[:, 0], lens1[:, 1],  '.', markersize = 20, label = 'Primary Lens Position', color = 'red')
        plt.plot(lens2[:, 0], lens2[:, 1],  '.', markersize = 20, label = 'Secondary Lens Position', color = 'blue')
    else:
        plt.plot(lens1[:, 0], lens1[:, 1],  linewidth = 4, label = 'Primary Lens Position', color = 'red')
        plt.plot(lens2[:, 0], lens2[:, 1],  linewidth = 4, label = 'Secondary Lens Position', color = 'blue')



    for ii in range(5):
        if ii == 0:
            label_pri = 'Image Positions'
            #label_sec = 'Secondary Image Position'
        else:
            label_pri = ''
            label_sec = ''
        plt.plot(img_pri[:, ii, 0], img_pri[:, ii, 1], '.', linewidth = .1, alpha = 0.5, color = 'orange', label = label_pri)
        plt.plot(img_sec[:, ii, 0], img_sec[:, ii, 1], '.', linewidth = .1, alpha = 0.5, color = 'orange')

    #plt.title('Change in Primary and Secondary Lens and Source Position (Keplerian Orbit)')
    
    plt.xlabel(f'$\\Delta$ RA') 
    plt.ylabel(f'$\\Delta$ Dec')
    
    labels =['Primary Source Trajectory','Secondary Source Trajectory','Primary Lens Trajectory', 'Secondary Lens Trajectory', 'Images']
    ps = mpatches.Patch(facecolor='green', edgecolor = 'k') # This will create a red bar with black borders, you can leave out edgecolor if you do not want the borders
    ss = mpatches.Patch(facecolor='hotpink', edgecolor = 'k')
    pl = mpatches.Patch(facecolor='red', edgecolor = 'k')
    sl = mpatches.Patch(facecolor='blue', edgecolor = 'k')
    im = mpatches.Patch(facecolor='orange', edgecolor = 'k')
    fig.legend(handles = [ps, ss, pl, sl, im], labels=labels,
    loc='center left',
    bbox_to_anchor=(.9, 0.5),
    borderaxespad=0,
    frameon=False
)
    
    tright = .92
    ttop = .65
    #fig.text(tright, ttop - .1 , 't0 = {0:.2f} (MJD)'.format(bsbl.t0))
    #fig.text(tright, ttop - .15 , 'u0     = {0:.2f}'.format(bsbl.u0_amp))
    ##fig.text(tright, ttop - .2 , 'u0_pyL = {0:.3f}'.format(pylima_u0))
    #fig.text(tright, ttop - .2 , 'tE = {0:.2f} (day)'.format(bsbl.tE))
    
   # if bsbl.orbitFlag=='Keplerian':
        #fig.text(tright, ttop - .25 , 'iL = {0:.2f} (deg)'.format(bsbl.iL))
        #fig.text(tright, ttop - .3 , 'eL = {0:.2f}'.format(bsbl.eL))
        #fig.text(tright, ttop - .35 , 'pL = {0:.2f} (days)'.format(bsbl.pL))
        #fig.text(tright, ttop - .4 , 'iS = {0:.2f} (deg)'.format(bsbl.iS))
        #fig.text(tright, ttop - .45 , 'eS = {0:.2f}'.format(bsbl.eS))
        #fig.text(tright, ttop - .5 , 'pS = {0:.2f} (days)'.format(bsbl.pS))

              
    #plt.legend(loc='lower left') 
    
    return t, img, amp

def get_magnification_map(chosen_model, grid_size=None, plot_radius=None,
                          lim=None, bins=400, cmap='seismic', t=None,
                          overlay_caustics=True, N_pts=400, show=True,
                          ax=None):
    """Inverse-ray-shoot magnification map at one epoch.

    Works for PSBL / PSTL (2 or 3 lenses), PhotAstrom (arcsec) and
    phot-only (Einstein radii). Overlay caustics when the model
    implements :meth:`get_caustics`.

    Parameters
    ----------
    chosen_model : model object
        PSBL or PSTL instance.
    grid_size, plot_radius, lim : float or None
        Image-plane half-width, source-plane clip radius, and axis
        limit. ``None`` picks a scale from the Einstein radius
        (PhotAstrom, arcsec) or 2 ``thetaE`` (phot-only).
    bins : int
        Ray-shoot grid and histogram resolution.
    cmap : str
        Matplotlib colormap.
    t : float or None
        Epoch (MJD). Default is ``t0``.
    overlay_caustics : bool
        Draw :meth:`get_caustics` on the map.
    N_pts : int
        Caustic samples if overlaying.
    show : bool
        Call ``plt.show()``.
    ax : matplotlib Axes or None
        Existing axes, or create a new figure.

    Returns
    -------
    ax : matplotlib Axes
    """
    if t is None:
        t = chosen_model.t0
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))

    zs, masses = _resolved_lens_complex(chosen_model, t_arr)
    photastrom = _model_is_photastrom(chosen_model)

    # Default window: a few Einstein radii around the lenses.
    if photastrom and hasattr(chosen_model, 'thetaE_amp'):
        ein_as = float(chosen_model.thetaE_amp) * 1e-3
    else:
        ein_as = 1.0
    if grid_size is None:
        grid_size = 4.0 * ein_as
    if plot_radius is None:
        rclip2 = (6.0 * ein_as) ** 2
    else:
        # Linear source-plane clip radius, squared for the cut.
        rclip2 = float(plot_radius) ** 2
    if lim is None:
        lim = 3.0 * ein_as

    center = np.array([np.mean(np.real(zs)), np.mean(np.imag(zs))])
    xmin, xmax = center[0] - grid_size, center[0] + grid_size
    ymin, ymax = center[1] - grid_size, center[1] + grid_size
    x = np.linspace(xmin, xmax, bins)
    y = np.linspace(ymin, ymax, bins)
    xgrid, ygrid = np.meshgrid(x, y)
    zgrid = xgrid + 1j * ygrid

    # Inverse ray shoot; pad missing tertiary with zero mass.
    m1 = masses[0]
    m2 = masses[1] if len(masses) > 1 else 0.0
    z1 = zs[0]
    z2 = zs[1] if len(zs) > 1 else 0.0
    m3 = masses[2] if len(masses) > 2 else 0.0
    z3 = zs[2] if len(zs) > 2 else 0.0
    w_points = get_source_pos(zgrid, m1, m2, z1, z2, m3=m3, z3=z3)

    # Clip rays that land far from the lens system.
    dist2 = (w_points.real - center[0]) ** 2 + (w_points.imag - center[1]) ** 2
    ok = dist2 < rclip2
    wreal = w_points[ok].real
    wimag = w_points[ok].imag

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    H, xedges, yedges = np.histogram2d(wreal, wimag, bins=bins)
    val = ax.imshow(
        H.T, origin='lower',
        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
        cmap=cmap)
    fig = ax.figure
    fig.colorbar(val, ax=ax, label='ray density')

    colors = ['k', '0.4', 'C3']
    for i, zL in enumerate(zs):
        ax.plot(zL.real, zL.imag, marker='*', ms=10, color=colors[i % 3],
                linestyle='None', label=f'lens {i + 1}')

    if overlay_caustics and hasattr(chosen_model, 'get_caustics'):
        caus = np.asarray(chosen_model.get_caustics(t_arr, N_pts=N_pts))
        thetaE = _model_thetaE_plot(chosen_model)
        if thetaE is not None:
            # Caustics are Einstein units; map is native (arcsec).
            caus = caus * (thetaE * 1e-3)
        ax.scatter(np.real(caus), np.imag(caus), s=1, c='w', alpha=0.6,
                   label='caustics')

    ax.set_xlim(center[0] + lim, center[0] - lim)
    ax.set_ylim(center[1] - lim, center[1] + lim)
    ax.set_aspect('equal')
    if photastrom:
        ax.set_xlabel(r'$\Delta\alpha^*$ (arcsec)')
        ax.set_ylabel(r'$\Delta\delta$ (arcsec)')
    else:
        ax.set_xlabel(r'East ($\theta_E$)')
        ax.set_ylabel(r'North ($\theta_E$)')
    ax.set_title('Magnification map')
    ax.legend(fontsize=8, loc='best')
    if show:
        plt.show()

    return ax

def get_magnification_map_timedep(chosen_model, time_skip = 500, time_choice = 1000, grid_size = 0.0312, plot_radius = 0.0156, time_steps=300, cmap = 'seismic', lim = 0.01, bins=6000):
    """
    Same as get_magnification_map() but for arbitrary time of your chosing. This function will generate a 2x2 grid with magnification maps for four times. 

    Parameters
    ----------
    chosen_model : model object
        The  model to use for plotting.

    time_choice : int
        Time before t0 to generate the first magnification map
    time_skip : int
        Intervals in the time array. 
        
    grid_size : float
        Window size in which the magnification map is generated. 

    plot_radius : float
        Radius within which the magnification map is generated.
    
    lim : float
        Limits on x and y axis for plotting purposes

    bins : int
        For the resolution of the magnification maps
    """

    # An 8000 x 8000 grid takes a few seconds to run.

    # Get lenses info

    def helper(t_obs, grid_size, plot_radius):
        m1 = chosen_model.m1
        m2 = chosen_model.m2
        _xL = chosen_model.get_resolved_lens_astrometry(t_obs=np.array([t_obs]))
        xL1_0, xL2_0 = _xL[:, 0], _xL[:, 1]
        z1 = xL1_0[0][0] + 1j*xL1_0[0][1]
        z2 = xL2_0[0][0] + 1j*xL2_0[0][1]
    
        # Set up magnification map grid, centered on lens.
        # zgrid are the image positions, where the shots end.
        # We want to find where they start (source plane), i.e.
        # inverse ray shooting
        grid_center = chosen_model.xL0 *1e-3
        grid_size = grid_size # Probably a better way to do this...
        plot_radius = plot_radius
        print(grid_size)
        print(plot_radius)

    
        xmin = grid_center[0] - grid_size
        xmax = grid_center[0] + grid_size
        ymin = grid_center[1] - grid_size
        ymax = grid_center[1] + grid_size
    
        x = np.linspace(xmin, xmax, 8000)
        y = np.linspace(ymin, ymax, 8000)
        xgrid, ygrid = np.meshgrid(x,y)
        zgrid = xgrid + 1j*ygrid
    
        # Get the source positions 
        w_points = plot_models.get_source_pos(zgrid, m1, m2, z1, z2)
    
        # There's a few points that get shot out far away
        # This trims them out
        dist2 = (w_points.real**2 + w_points.imag**2)
    
        # Separate into real and imaginary componenest for plotting
        wreal = w_points[np.where(dist2 < plot_radius)].real
        wimag = w_points[np.where(dist2 < plot_radius)].imag
    
        return z1, z2, wreal, wimag

    fig, ax = plt.subplots(2, 2, figsize=(25, 20))
    index = 0
    time = chosen_model.t0-time_choice
    count=0
    time_array = np.array([time, time+time_choice, time+time_choice*2, time+time_choice*3])
    phot = chosen_model.get_photometry(time_array)

    plt.title('Magnification Map')
    for i in range(0,2):
        for j in range(0,2):
            z1, z2, wreal, wimag = helper(time, grid_size, plot_radius)
            H, xedges, yedges = np.histogram2d(wreal, wimag, bins=bins)
            val = ax[i][j].imshow(H.T, origin='lower', extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], norm=mpl.colors.CenteredNorm(), cmap=cmap)
            ax[i][j].plot(z1.real, z1.imag, markersize = 30, color = 'black', marker = '.', label = 'Primary Lens')
            ax[i][j].plot(z2.real, z2.imag, markersize = 20, color = 'darkslategrey', marker = 'H', label = 'Secondary Lens')
            ax[i][j].set_xlim(-lim, lim)
            ax[i][j].set_ylim(-lim, lim)
            ax[i][j].set_title(f'Time:{time}')
            ax[i][j].set_ylabel('Dec')
            ax[i][j].set_xlabel('RA')
            ax[i][j].legend(markerscale = 1)
            fig.colorbar(val)
            time = time + time_skip

def _images_amps_for_sources(psbl, w):
    """
    Image positions and amplifications for arbitrary source positions.

    Mirrors :meth:`PSBL.get_all_arrays` (rescaled root finding) for a
    fixed lens configuration at ``t0``.

    Parameters
    ----------
    psbl : PSBL model
        Model supplying the lens positions and masses.
    w : numpy array, dtype=complex, shape = [N]
        Source positions in the model's native units (arcsec for
        PhotAstrom, Einstein radii for phot-only).

    Returns
    -------
    images : numpy array, dtype=complex, shape = [N, N_images]
        Image positions; NaN for missing images.
    amps : numpy array, shape = [N, N_images]
        Image amplifications.
    """
    # Lens positions at t0, repeated for every source position.
    zs, _masses = _resolved_lens_complex(psbl, np.array([psbl.t0]))
    zs = np.asarray(zs).ravel()
    z1 = np.full(w.shape, zs[0], dtype=complex)
    z2 = np.full(w.shape, zs[1], dtype=complex)

    # Rescale into a unit box, solve, and undo the rescaling.
    rw, rz1, rz2, m1, m2, scale, shift = psbl.rescale_complex_pos(
        w.copy(), z1.copy(), z2.copy())
    tol = psbl.root_tol
    psbl.root_tol = tol * scale
    rimg = psbl.get_image_pos_arr(rw, rz1, rz2, m1, m2)
    psbl.root_tol = tol
    images = rimg / scale[:, None] + shift[:, None]

    amps = psbl.get_amp_arr(images, z1, z2)
    return images, amps


def get_centroid_shift_map(model, grid_size=6.0, plot_radius=None, lim=6.0,
                           bins=241, cmap='inferno', savefile='csmap.png',
                           show=True):
    """
    Map the dark-lens flux-weighted image centroid shift on the source plane.

    For each source on a regular grid, solve for the PSBL images at ``t0``
    and plot ``|centroid - source|`` in milliarcseconds. This matches the
    paper-1 ``csmap`` construction (forward ray shooting), not inverse
    ray shooting.

    Parameters
    ----------
    model : PSBL PhotAstrom model
        Binary-lens model with sky positions in arcsec. The map uses the
        lens geometry at ``model.t0`` and assumes dark lenses (image
        centroid only; no luminous-lens contamination).
    grid_size : float, optional
        Half-width of the source grid about the lens CoM (mas).
    plot_radius : float or None, optional
        Unused; kept for backward compatibility with the old signature.
    lim : float, optional
        Plot axis limit about the CoM (mas). Default matches ``grid_size``.
    bins : int, optional
        Number of source-grid points along each side.
    cmap : str, optional
        Matplotlib colormap name.
    savefile : str, optional
        Output PNG path.
    show : bool, optional
        If True, call ``plt.show()``.

    Returns
    -------
    shift_map : numpy array, shape = [bins, bins]
        Centroid shift in mas. Rows are North, columns are East
        (``imshow`` with ``origin='lower'``).
    """
    if not _model_is_photastrom(model):
        raise ValueError('get_centroid_shift_map expects a PhotAstrom model '
                         '(sky positions in arcsec).')

    if lim is None:
        lim = grid_size

    # Lens positions at t0 (arcsec -> mas) and CoM for centering.
    zs, _masses = _resolved_lens_complex(model, np.array([model.t0]))
    z1_mas = zs[0] * 1e3
    z2_mas = zs[1] * 1e3
    if hasattr(model, 'mLp') and hasattr(model, 'mLs'):
        w_p = model.mLp / (model.mLp + model.mLs)
    else:
        w_p = model.m1 / (model.m1 + model.m2)
    com_mas = w_p * z1_mas + (1.0 - w_p) * z2_mas

    # Source-plane grid in mas, centered on the lens CoM.
    x = np.linspace(-grid_size, grid_size, bins) + com_mas.real
    y = np.linspace(-grid_size, grid_size, bins) + com_mas.imag
    xx, yy = np.meshgrid(x, y)
    w_mas = xx + 1j * yy
    w_as = w_mas.ravel() * 1e-3

    # Forward solve: images and amps for every source.
    images, amps = _images_amps_for_sources(model, w_as)
    ok = np.isfinite(images) & np.isfinite(amps)
    a = np.where(ok, amps, 0.0)
    a_sum = np.sum(a, axis=1)
    cen = np.sum(np.where(ok, images, 0.0) * a, axis=1) / a_sum

    # |centroid - source| in mas; invalid solves -> NaN.
    shift = np.abs(cen - w_as) * 1e3
    shift[~np.isfinite(shift) | (a_sum <= 0)] = np.nan
    shift_map = shift.reshape(bins, bins)

    # Relative coordinates for the axes (CoM at the origin).
    extent = [x[0] - com_mas.real, x[-1] - com_mas.real,
              y[0] - com_mas.imag, y[-1] - com_mas.imag]
    vmax = np.nanpercentile(shift_map, 99.9)

    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    im = ax.imshow(shift_map, origin='lower', extent=extent, cmap=cmap,
                   vmin=0.0, vmax=vmax)
    fig.colorbar(im, ax=ax, label=r'$|\vec{\delta}_{c}|$ (mas)')

    ax.plot(z1_mas.real - com_mas.real, z1_mas.imag - com_mas.imag,
            'k.', ms=10, label='Primary Lens')
    ax.plot(z2_mas.real - com_mas.real, z2_mas.imag - com_mas.imag,
            'g^', ms=10, label='Secondary Lens')
    ax.set_xlim(lim, -lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r'$\Delta\alpha^*$ (mas)')
    ax.set_ylabel(r'$\Delta\delta$ (mas)')
    ax.legend(loc='best', fontsize=9)
    fig.tight_layout()
    fig.savefig(savefile, dpi=130)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return shift_map



def compare_model_pkg_phot_amp(bagle_mod, time_arr, amp_pylima=None, amp_vbmicr=None, amp_mulens=None,
                          savefile='compare_model_pkg_phot_amp.png'):
    """
    Make plots to compare a BAGLE model against PyLIMA, VBM, and MulensModel. This function
    only produces a plot of the amplifications and residuals.
    """
    # Get the BAGLE amplification.
    amp_bagle = bagle_mod.get_amplification(time_arr)

    # Use the following color table.
    cmap = plt.colormaps['tab10']
    colors = cmap(np.linspace(0, 1, 10))

    ##########
    # Make the figure
    ##########
    plt.close(2)
    fig, ax = plt.subplots(2, 1, sharex=True, num=2)

    if amp_pylima is not None:
        ax[0].plot(time_arr, amp_pylima, label='pyLIMA', color=colors[1], ls='-', lw=2, marker='None')
        ax[1].plot(time_arr, amp_pylima - amp_bagle, 'o', color=colors[1], ls='-', lw=2, ms=3,label='pyLIMA - BAGLE')
    if amp_vbmicr is not None:
        ax[0].plot(time_arr, amp_vbmicr, label='VBMicrolensing', color=colors[2], ls=':', lw=2, marker='None')
        ax[1].plot(time_arr, amp_vbmicr - amp_bagle, '^', color=colors[2], ls=':', lw=2, ms=3, label='VBMicrolensing - BAGLE')
    if amp_mulens is not None:
        ax[0].plot(time_arr, amp_mulens, label='MuLensModel', color=colors[3], ls='-.', lw=2, marker='None')
        ax[1].plot(time_arr, amp_mulens - amp_bagle, 'x', color=colors[3], ls='-.', lw=2, ms=3, label='MuLensModel - BAGLE')

    ax[0].plot(time_arr, amp_bagle, label='BAGLE', color=colors[0], ls='-', lw=2, marker='None')

    ax[0].set_ylabel('Amplification')
    ax[0].legend(loc='upper right', fontsize=12)
    ax[1].legend(loc='upper left', fontsize=12)
    ax[1].set_ylabel('Difference')
    ax[1].set_xlabel('Time (MJD)')

    fig.savefig(savefile)

    print('compare_model_pkg_amp: BAGLE parameters')
    print(f"$t_{{E,\\odot}}={bagle_mod.tE:.0f}$ days, " +
          f"$u_{{0,\\odot}}={bagle_mod.u0_amp:.1f}$, " +
          f"$t_{{0,\\odot}}={bagle_mod.t0:.0f}$ MJD, " +
          f"$b_{{sff}}[0]={bagle_mod.b_sff[0]:.0f}$, " +
          f"$mag_S[0]={bagle_mod.mag_src[0]:.0f}$ mag"
          )

    return


def compare_model_pkg_phot_astrom_amp(time_arr, amp_bagle, amp_pylima=None, amp_vbmicr=None,
                          savefile='compare_model_pkg_phot_astrom_amp.png'):
    """
    Make plots to compare a BAGLE model against PyLIMA and VBM. This function
    only produces a plot of the amplifications and residuals.

    This function supports all BAGLE photometry + astrometry models.
    """
    # Use the following color table.
    cmap = plt.colormaps['tab10']
    colors = cmap(np.linspace(0, 1, 10))

    ##########
    # Make the figure
    ##########
    plt.close(2)
    fig, ax = plt.subplots(2, 1, sharex=True, num=2)

    if amp_pylima is not None:
        ax[0].plot(time_arr, amp_pylima, label='pyLIMA', color=colors[1], ls='-', lw=2, marker='None')
        ax[1].plot(time_arr, amp_pylima - amp_bagle, 'o', color=colors[1], ls='-', lw=2, ms=3, label='pyLIMA - BAGLE')
    if amp_vbmicr is not None:
        ax[0].plot(time_arr, amp_vbmicr, label='VBMicrolensing', color=colors[2], ls=':', lw=2, marker='None')
        ax[1].plot(time_arr, amp_vbmicr - amp_bagle, '^', color=colors[2], ls=':', lw=2, ms=3, label='VBMicrolensing - BAGLE')

    ax[0].plot(time_arr, amp_bagle, label='BAGLE', color=colors[0], ls='-', lw=2, marker='None')

    ax[0].set_ylabel('Amplification')
    ax[0].legend(loc='upper right', fontsize=12)

    ax[1].legend(loc='upper left', fontsize=12)
    ax[1].set_ylabel('Difference')
    ax[1].set_xlabel('Time (MJD)')

    fig.savefig(savefile)

    return

def compare_model_pkg_phot_astrom_uamp(time_arr, uamp_bagle, uamp_pylima=None, uamp_vbmicr=None,
                                       savefile='compare_model_pkg_phot_astrom_uamp.png'):
    """
    Make plot of the amplitude of the u vector for different packages. This plots only
    photometry + astrometry models from BAGLE, pyLIMA, and VBM.
    """
    # Use the following color table.
    cmap = plt.colormaps['tab10']
    colors = cmap(np.linspace(0, 1, 10))

    ##########
    # Make u-Amplitude Figure
    ##########
    fig, ax = plt.subplots(2, 1, sharex=True, num=2)

    if uamp_pylima is not None:
        ax[0].plot(time_arr, uamp_pylima, label='pyLIMA', color=colors[1], ls='-', lw=2, marker='None')
        ax[1].plot(time_arr, uamp_pylima - uamp_bagle, color=colors[1], label='pyLIMA - BAGLE', ls='-', lw=2, marker='None')
    if uamp_vbmicr is not None:
        ax[0].plot(time_arr, uamp_vbmicr, label='VBMicrolensing', color=colors[2], ls=':', lw=2, marker='None')
        ax[1].plot(time_arr, uamp_vbmicr - uamp_bagle, color=colors[2], label='VBMicrolensing - BAGLE', ls=':', lw=2, marker='None')

    ax[0].plot(time_arr, uamp_bagle, label='BAGLE', color=colors[0], ls='-', lw=2, marker='None')

    ax[0].set_ylabel('u ($\\theta_E$)')
    ax[0].legend(loc='upper right', fontsize=12)
    ax[1].legend(loc='lower right', fontsize=12)
    ax[1].set_ylabel('Diff')
    ax[1].set_xlabel('Time (MJD)')

    fig.savefig(savefile)

    return


def compare_model_pkg_phot_astrom_uvec(time_arr, uvec_bagle, uvec_pylima=None, uvec_vbmicr=None,
                                       savefile='compare_model_pkg_phot_astrom_uvec.png'):
    """
    Make plot of the amplitude of the u vector for different packages. This plots only
    photometry + astrometry models from BAGLE, pyLIMA, and VBM.
    """
    # Use the following color table.
    cmap = plt.colormaps['tab10']
    colors = cmap(np.linspace(0, 1, 10))

    ##########
    # Make uvec Astrometry Figure
    ##########
    fig, ax = plt.subplots(2, 2, sharex=True, num=3, figsize=(12, 6))
    plt.subplots_adjust(left=0.12, right=0.98, top=0.98, wspace=0.3)

    if uvec_pylima is not None:
        ax[0, 0].plot(time_arr, uvec_pylima[:, 0],
                      color=colors[1], label='pyLIMA',
                      ls='-', lw=2, marker='None')
        ax[0, 1].plot(time_arr, uvec_pylima[:, 1],
                      color=colors[1], label='pyLIMA',
                      ls='-', lw=2, marker='None')
        ax[1, 0].plot(time_arr, uvec_pylima[:, 0] - uvec_bagle[:, 0],
                      color=colors[1], label='pyLIMA - BAGLE',
                      ls='-', lw=2, marker='None')
        ax[1, 1].plot(time_arr, uvec_pylima[:, 1] - uvec_bagle[:, 1],
                      color=colors[1], label='pyLIMA - BAGLE',
                      ls='-', lw=2, marker='None')
        
    if uvec_vbmicr is not None:
        ax[0, 0].plot(time_arr, uvec_vbmicr[:, 0], 
                      color=colors[2], label='VBM',  
                      ls=':', lw=2, marker='None')
        ax[1, 0].plot(time_arr, uvec_vbmicr[:, 0] - uvec_bagle[:, 0], 
                      color=colors[2], label='VBM - BAGLE', 
                      ls=':', lw=2, marker='None')
        ax[1, 1].plot(time_arr, uvec_vbmicr[:, 1] - uvec_bagle[:, 1], 
                      color=colors[2], label='VBM - BAGLE', 
                      ls='-', lw=2, marker='None')
        ax[0, 1].plot(time_arr, uvec_vbmicr[:, 1], 
                      color=colors[2], label='VBM', 
                      ls='-', lw=2, marker='None')

    ax[0, 0].plot(time_arr, uvec_bagle[:, 0], label='BAGLE', color=colors[0], ls='-', lw=2, marker='None')
    ax[0, 1].plot(time_arr, uvec_bagle[:, 1], label='BAGLE', color=colors[0], ls='-', lw=2, marker='None')

    ax[0, 0].set_ylabel('u$_E$')
    ax[0, 0].legend(loc='upper right', fontsize=12)

    ax[1, 0].legend(loc='upper left', fontsize=12)
    ax[1, 0].set_ylabel('Difference')
    ax[1, 0].set_xlabel('Time (MJD)')

    ax[0, 1].set_ylabel('u$_N$')
    ax[0, 1].legend(loc='upper right', fontsize=12)

    ax[1, 1].legend(loc='upper left', fontsize=12)
    ax[1, 1].set_ylabel('Difference')
    ax[1, 1].set_xlabel('Time (MJD)')

    fig.savefig(savefile)

    return


def compare_model_pkg_phot_astrom_xSxL(time_mjd, xS_bagle, xL_bagle,
                                       xS_pylima=None, xL_pylima=None,
                                       xS_vbmicr=None, xL_vbmicr=None,
                                       savefile='compare_model_pkg_phot_astrom_xSxL.png'):
    """
    Make plot of the soure and lens position on the sky for different packages. This plots only
    photometry + astrometry models from BAGLE, pyLIMA, and VBM.
    """
    # Use the following color table.
    cmap = plt.colormaps['tab10']
    colors = cmap(np.linspace(0, 1, 10))

    ##########
    # Make Unlensed Astrometry Figure
    ##########
    fig, ax = plt.subplots(2, 2, sharex=True, num=4, figsize=(12, 6))
    plt.subplots_adjust(left=0.12, right=0.98, top=0.98, wspace=0.3)

    # ax[0, 0] == East vs. time
    # ax[0, 1] == North vs. time
    # ax[1, 0] == East residuals vs. time (mod - BAGLE)
    # ax[1, 1] == North residual vs. time (mod - BAGLE)

    if xS_pylima is not None:
        ax[0,0].plot(time_mjd, xS_pylima[:, 0] * 1e3,
                     label='xS$_{pyLIMA}$', color=colors[1],
                     ls='-', lw=2, marker='None')
        ax[0,0].plot(time_mjd, xL_pylima[:, 0] * 1e3,
                     label='xL$_{pyLIMA}$', color=colors[1],
                     ls=':', lw=2, marker='None')

        ax[0,1].plot(time_mjd, xS_pylima[:, 1] * 1e3,
                     label='xS$_{pyLIMA}$', color=colors[1],
                     ls='-', lw=2, marker='None')
        ax[0,1].plot(time_mjd, xL_pylima[:, 1] * 1e3,
                     label='xL$_{pyLIMA}$', color=colors[1],
                     ls=':', lw=2, marker='None')

        ax[1, 0].plot(time_mjd, (xS_pylima[:, 0] - xS_bagle[:, 0]) * 1e3,
                      label='xS$_{pyLIMA}$ - xS$_{BAGLE}$',
                      color=colors[1], ls='-', lw=2, marker='None')
        ax[1, 0].plot(time_mjd, (xL_pylima[:, 0] - xL_bagle[:, 0]) * 1e3,
                      label='xL$_{pyLIMA}$ - xL$_{BAGLE}$',
                      color=colors[1], ls=':', lw=2, marker='None')

        ax[1, 1].plot(time_mjd, (xS_pylima[:, 1] - xS_bagle[:, 1]) * 1e3,
                      label='xS$_{pyLIMA}$ - xS$_{BAGLE}$',
                      color=colors[1], ls='-', lw=2, marker='None')
        ax[1, 1].plot(time_mjd, (xL_pylima[:, 1] - xL_bagle[:, 1]) * 1e3,
                      label='xL$_{pyLIMA}$ - xL$_{BAGLE}$',
                      color=colors[1], ls=':', lw=2, marker='None')

    if xS_vbmicr is not None:
        ax[0,0].plot(time_mjd, xS_vbmicr[:, 0] * 1e3,
                     label='xS$_{VBM}$', color=colors[2],
                     ls='-', lw=2, marker='None')
        ax[0, 0].plot(time_mjd, xL_vbmicr[:, 0] * 1e3,
                      label='xL$_{VBM}$', color=colors[2],
                      ls=':', lw=2, marker='None')

        ax[0, 1].plot(time_mjd, xS_vbmicr[:, 1] * 1e3,
                      label='xS$_{VBM}$', color=colors[2],
                      ls='-', lw=2, marker='None')
        ax[0, 1].plot(time_mjd, xL_vbmicr[:, 1] * 1e3,
                      label='xL$_{VBM}$', color=colors[2],
                      ls=':', lw=2, marker='None')

        ax[1, 0].plot(time_mjd, (xS_vbmicr[:, 0] - xS_bagle[:, 0]) * 1e3,
                      label='xS$_{VBM}$ - xS$_{BAGLE}$',
                      color=colors[2], ls='-', lw=2, marker='None')
        ax[1, 0].plot(time_mjd, (xL_vbmicr[:, 0] - xL_bagle[:, 0]) * 1e3,
                      label='xL$_{VBM}$ - xL$_{BAGLE}$',
                      color=colors[2], ls=':', lw=2, marker='None')

        ax[1, 1].plot(time_mjd, (xS_vbmicr[:, 1] - xS_bagle[:, 1]) * 1e3,
                      label='xS$_{VBM}$ - xS$_{BAGLE}$',
                      color=colors[2], ls='-', lw=2, marker='None')
        ax[1, 1].plot(time_mjd, (xL_vbmicr[:, 1] - xL_bagle[:, 1]) * 1e3,
                      label='xL$_{VBM}$ - xL$_{BAGLE}$',
                      color=colors[2], ls=':', lw=2, marker='None')

    # E vs. t for BAGLE
    ax[0,0].plot(time_mjd, xS_bagle[:, 0] * 1e3,
                 label='xS$_{BAGLE}$', color=colors[0],
                 ls='-', lw=2, marker='None')

    ax[0,0].plot(time_mjd, xL_bagle[:, 0] * 1e3,
                 label='xL$_{BAGLE}$', color=colors[0],
                 ls=':', lw=2, marker='None')

    # N vs. t for BAGLE
    ax[0,1].plot(time_mjd, xS_bagle[:, 1] * 1e3,
                 label='xS$_{BAGLE}$', color=colors[0],
                 ls='-', lw=2, marker='None')

    ax[0,1].plot(time_mjd, xL_bagle[:, 1] * 1e3,
                 label='xL$_{BAGLE}$', color=colors[0],
                 ls=':', lw=2, marker='None')

    ax[0,0].legend(fontsize=12)
    ax[0,0].set_ylabel('$x_{\\odot} \\cdot \\hat{E}$ (mas)')
    ax[0,1].set_ylabel('$x_{\\odot} \\cdot \\hat{N}$ (mas)')
    ax[1,0].legend(fontsize=12)
    ax[1,0].set_ylabel('Difference')
    ax[1,0].set_xlabel("Time (MJD)")
    ax[1,1].set_ylabel('Difference')
    ax[1,1].set_xlabel("Time (MJD)")

    fig.savefig(savefile)

    return


def compare_model_pkg_phot_astrom_cent(time_mjd, ast_lensed_bagle,
                                       ast_lensed_pylima=None, ast_lensed_vbmicr=None,
                                       savefile='compare_model_pkg_phot_astrom_cent.png'):
    """
    Make plot of the lensed centroid on the sky for different packages. This plots only
    photometry + astrometry models from BAGLE, pyLIMA, and VBM.
    """
    # Use the following color table.
    cmap = plt.colormaps['tab10']
    colors = cmap(np.linspace(0, 1, 10))

    ##########
    # Make Lensed Astrometry Figure
    ##########
    fig, ax = plt.subplots(2, 2, sharex=True, num=5, figsize=(12, 6))
    plt.subplots_adjust(left=0.12, right=0.98, top=0.98, wspace=0.3)

    # ax[0, 0] == East vs. time
    # ax[0, 1] == North vs. time
    # ax[1, 0] == East residuals vs. time (mod - BAGLE)
    # ax[1, 1] == North residual vs. time (mod - BAGLE)

    # PyLIMA
    if ast_lensed_pylima is not None:
        ax[0,0].plot(time_mjd, ast_lensed_pylima[:, 0] * 1e3,
                     label='x$_{lensed,pyLIMA}$',
                     color=colors[1], ls='-', lw=2, marker='None')
        ax[0, 1].plot(time_mjd, ast_lensed_pylima[:, 1] * 1e3,
                      label='x$_{lensed,pyLIMA}$',
                      color=colors[1], ls='-', lw=2, marker='None')
        ax[1, 0].plot(time_mjd, (ast_lensed_pylima[:, 0] - ast_lensed_bagle[:, 0]) * 1e3,
                      label='x$_{lensed,pyLIMA}$ - x$_{lensed,BAGLE}$',
                      color=colors[1], ls='-', lw=2, marker='None')
        ax[1, 1].plot(time_mjd, (ast_lensed_pylima[:, 1] - ast_lensed_bagle[:, 1]) * 1e3,
                      label='x$_{lensed,pyLIMA}$ - x$_{lensed,BAGLE}$',
                      color=colors[1], ls='-', lw=2, marker='None')

        # VBM
    if ast_lensed_vbmicr is not None:
        ax[0,0].plot(time_mjd, ast_lensed_vbmicr[:, 0] * 1e3,
                     label='x$_{lensed,VBMicrolensing}$',
                     color=colors[2], ls='-', lw=2, marker='None')
        ax[0, 1].plot(time_mjd, ast_lensed_vbmicr[:, 1] * 1e3,
                      label='x$_{lensed,VBMicrolensing}$',
                      color=colors[2], ls='-', lw=2, marker='None')
        ax[1, 0].plot(time_mjd, (ast_lensed_vbmicr[:, 0] - ast_lensed_bagle[:, 0]) * 1e3,
                      label='x$_{lensed,VBM}$ - x$_{lensed,BAGLE}$',
                      color=colors[2], ls='-', lw=2, marker='None')
        ax[1, 1].plot(time_mjd, (ast_lensed_vbmicr[:, 1] - ast_lensed_bagle[:, 1]) * 1e3,
                      label='x$_{lensed,VBM}$ - x$_{lensed,BAGLE}$',
                      color=colors[2], ls='-', lw=2, marker='None')

    # BAGLE
    ax[0,0].plot(time_mjd, ast_lensed_bagle[:, 0] * 1e3,
                 label='x$_{lensed,BAGLE}$',
                 color=colors[0], ls='-', lw=2, marker='None')
    ax[0,1].plot(time_mjd, ast_lensed_bagle[:, 1] * 1e3,
                 label='x$_{lensed,BAGLE}$',
                 color=colors[0], ls='-', lw=2, marker='None')

    ax[0,0].legend(fontsize=12)
    ax[0,0].set_ylabel('$x_{\\odot} \\cdot \\hat{E}$ (mas)')
    ax[0,1].set_ylabel('$x_{\\odot} \\cdot \\hat{N}$ (mas)')
    ax[1,0].legend(fontsize=12)
    ax[1,0].set_ylabel('Difference')
    ax[1,0].set_xlabel("Time (MJD)")
    ax[1,1].set_ylabel('Difference')
    ax[1,1].set_xlabel("Time (MJD)")

    fig.savefig(savefile)

    return


# ==================================================
#
# Model and data plots
#
# ==================================================


def _count_data_sets(data, prefix):
    """
    Number of consecutive data sets ``prefix1, prefix2, ...`` in ``data``.

    Parameters
    ----------
    data : dict
        BAGLE data dictionary.
    prefix : str
        Key prefix, ``'t_phot'`` or ``'t_ast'``.

    Returns
    -------
    n_sets : int
        Number of data sets.
    """
    n_sets = 0
    while (prefix + str(n_sets + 1)) in data:
        n_sets += 1

    return n_sets


def _ast_filter_indices(data, n_phot_sets, n_ast_sets):
    """
    Model filter index of each astrometric data set.

    Follows ``MicrolensSolver.build_filt_index``: the unified filter list is
    the ``phot_data`` names followed by astrometry-only ``ast_data`` names.
    Without names, photometry and astrometry are paired in order.

    Parameters
    ----------
    data : dict
        BAGLE data dictionary (optional ``phot_data`` / ``ast_data``).
    n_phot_sets, n_ast_sets : int
        Numbers of photometric and astrometric data sets.

    Returns
    -------
    filt_index : list of int, length n_ast_sets
        ``filt_idx`` passed to the model for astrometric data set ``j``.
    """
    phot_names = data.get('phot_data')
    ast_names = data.get('ast_data')

    # Unlabeled data: astrometric set j belongs to filter j.
    labeled = (isinstance(ast_names, (list, tuple, np.ndarray))
               and len(ast_names) == n_ast_sets)
    if not labeled:
        return list(range(n_ast_sets))

    # Unified order: photometric names, then astrometry-only names.
    if isinstance(phot_names, (list, tuple, np.ndarray)):
        filt_names = [str(name) for name in phot_names][:n_phot_sets]
    else:
        filt_names = []
    for name in ast_names:
        if str(name) not in filt_names:
            filt_names.append(str(name))

    return [filt_names.index(str(name)) for name in ast_names]


def plot_model_and_data(mod, data, input_model=None, outfile_root=None,
                        suffix='', zoomx=None, zoomy=None, zoomy_res=None,
                        ast_filt_index=None, plot_parameters=True,
                        mnest_results=None, fitter=None, N_traces=50):
    """
    Plot a model over photometric and astrometric data.

    Makes the same figures as ``MicrolensSolver.plot_model_and_data`` (it
    calls the same plotting functions in :mod:`bagle.model_fitter`), but
    needs only a model object and a data dictionary, not a fitter. Works for
    ``bagle.model`` and ``bagle.model_jax`` models, including Gaia
    along-scan astrometry (``scan_angle<n>``).

    Parameters
    ----------
    mod : model object
        Model to plot (``photometryFlag`` / ``astrometryFlag`` select the
        figures).
    data : dict
        BAGLE data dictionary: ``t_phot<n>``, ``mag<n>``, ``mag_err<n>``
        and/or ``t_ast<n>``, ``xpos<n>``, ``ypos<n>``, ``xpos_err<n>``,
        ``ypos_err<n>`` (optional ``scan_angle<n>``, ``phot_data``,
        ``ast_data``).
    input_model : model object, optional
        Second model drawn for comparison (e.g. the input of a simulation).
    outfile_root : str, optional
        Path prefix. When given, figures are saved as
        ``<outfile_root><name><suffix>.png`` with the fitter's names
        (``phot_and_residuals_1``, ``astr_on_sky_1``, ...).
    suffix : str, optional
        Appended to every saved file name.
    zoomx, zoomy, zoomy_res : list of [float, float], optional
        Per-photometric-data-set axis limits; any of them adds a zoomed
        photometry figure.
    ast_filt_index : list of int, optional
        Model filter index of each astrometric data set. By default it is
        derived from ``phot_data`` / ``ast_data`` as in the fitter.
    plot_parameters : bool, optional
        Also make the parameter-listing figure (and, when saving, the
        ``parameters_png.txt`` file).
    mnest_results : astropy.table.Table, optional
        Posterior samples; with ``fitter``, ``N_traces`` random draws are
        overplotted.
    fitter : MicrolensSolver, optional
        Used only to build the trace models from ``mnest_results``.
    N_traces : int, optional
        Number of posterior traces.

    Returns
    -------
    figs : dict
        Figure name (as in the saved file name, without suffix) to
        ``matplotlib.figure.Figure``.

    Notes
    -----
    The plotting functions draw into fixed pyplot figure numbers, so each
    figure is closed in pyplot as soon as it is made (otherwise the next
    plot would draw over it). The returned figures stay usable: save them
    with ``fig.savefig`` or show one in a notebook by evaluating it
    (``figs['phot_and_residuals_1']``) or with ``display(fig)``.
    """
    # Imported here: model_fitter pulls in the sampler packages.
    from bagle import model_fitter as mf

    figs = {}

    def keep(name, fig):
        # Record one figure under its fitter name, save it (optional), and
        # release its pyplot number so the next plot gets a new figure.
        if fig is None:
            return None
        figs[name] = fig
        if outfile_root is not None:
            fig.savefig(outfile_root + name + suffix + '.png')
        plt.close(fig)
        return None

    # Number of data sets of each kind.
    n_phot_sets = _count_data_sets(data, 't_phot')
    n_ast_sets = _count_data_sets(data, 't_ast')

    # Parameter listing.
    if plot_parameters:
        keep('parameters', mf.plot_params(mod))
        if outfile_root is not None:
            with open(outfile_root + 'parameters_png.txt', 'w') as f:
                mf.save_params(mod, f)

    # Photometry: one figure per data set, plus zoomed and GP versions.
    if getattr(mod, 'photometryFlag', False):
        for i in range(n_phot_sets):
            gp = bool(getattr(mod, 'use_gp_phot', [False] * n_phot_sets)[i])
            kw = dict(input_model=input_model, dense_time=True,
                      residuals=True, filt_index=i,
                      mnest_results=mnest_results, fitter=fitter,
                      N_traces=N_traces)
            name = 'phot_and_residuals_' + str(i + 1)
            keep(name, mf.plot_photometry(data, mod, gp=gp, **kw))

            # Zoomed copy with the per-data-set limits.
            zoom = dict(zoomx=None if zoomx is None else zoomx[i],
                        zoomy=None if zoomy is None else zoomy[i],
                        zoomy_res=None if zoomy_res is None else zoomy_res[i])
            if any(v is not None for v in zoom.values()):
                keep(name + 'zoom', mf.plot_photometry(data, mod, gp=gp,
                                                       **kw, **zoom))

            # GP-specific panels (and their zoomed copy).
            if gp:
                gp_kw = dict(input_model=input_model, dense_time=True,
                             residuals=True, filt_index=i, gp=gp)
                keep('phot_and_residuals_gp_' + str(i + 1),
                     mf.plot_photometry_gp(data, mod, **gp_kw))
                if any(v is not None for v in zoom.values()):
                    keep('phot_and_residuals_gp_' + str(i + 1) + 'zoom',
                         mf.plot_photometry_gp(
                             data, mod, mnest_results=mnest_results,
                             N_traces=N_traces, fitter=fitter, **gp_kw,
                             **zoom))

    # Astrometry: the plot_astrometry figure list per data set.
    if getattr(mod, 'astrometryFlag', False) and n_ast_sets > 0:
        if ast_filt_index is None:
            ast_filt_index = _ast_filter_indices(data, n_phot_sets,
                                                 n_ast_sets)

        for i in range(n_ast_sets):
            fig_list = mf.plot_astrometry(
                data, mod, input_model=input_model, dense_time=True,
                n_phot_sets=n_phot_sets, data_filt_index=i,
                filt_index=ast_filt_index[i], mnest_results=mnest_results,
                fitter=fitter, N_traces=N_traces)
            n = str(i + 1)

            # Figures shared by 2-D and Gaia along-scan data.
            names = {0: 'astr_on_sky_' + n, 5: 'astr_remove_pm_' + n,
                     6: 'astr_on_sky_unlensed' + n,
                     9: 'astr_longtime_remove_pm' + n}

            if data.get('scan_angle' + n) is None:
                # East / North time series.
                names.update({1: 'astr_time_RA_' + n, 2: 'astr_time_Dec_' + n,
                              3: 'astr_time_RA_remove_pm_' + n,
                              4: 'astr_time_Dec_remove_pm_' + n,
                              7: 'astr_longtime_RA_remove_pm' + n,
                              8: 'astr_longtime_Dec_remove_pm' + n,
                              10: 'astr_time_RA_remove_pm_keep_par_' + n,
                              11: 'astr_time_Dec_remove_pm_keep_par_' + n})
            else:
                # Gaia along-scan (AL), and across-scan (AC) if measured.
                names.update({1: 'astr_time_AL_' + n,
                              3: 'astr_time_AL_remove_pm_' + n,
                              10: 'astr_time_AL_remove_pm_keep_par_' + n})
                if data.get('ypos' + n) is not None:
                    names.update({2: 'astr_time_AC_' + n,
                                  4: 'astr_time_AC_remove_pm_' + n,
                                  11: 'astr_time_AC_remove_pm_keep_par_' + n})

            for k, name in names.items():
                if k < len(fig_list):
                    keep(name, fig_list[k])

            # Figures the fitter does not save are closed too.
            for k, fig in enumerate(fig_list):
                if k not in names and fig is not None:
                    plt.close(fig)

    return figs


# ==================================================
#
# Event summary plots (consistent style; one HTML page per event)
#
# ==================================================

# Okabe-Ito palette (distinguishable with common colour-vision deficiencies),
# one colour per data set in a fixed order.
_EVENT_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00',
                 '#56B4E9', '#F0E442', '#000000']

# Marker shapes for data sets, by model filter index (same order as the
# colours), so a data set has the same colour and symbol in every figure.
_EVENT_MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', 'h']

# Model and comparison-model line colours.
_MODEL_COLOR = '#222222'
_INPUT_COLOR = '#888888'

# Shared matplotlib settings for the event plots.
_EVENT_STYLE = {
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 11,
    'legend.fontsize': 8.5,
    'legend.frameon': False,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.4,
    'errorbar.capsize': 0,
    'figure.dpi': 110,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
}

# Units of common parameter names (the astrometric classes use arcsec and
# mas; photometry-only classes use Einstein radii for sep and radiusS).
_PARAM_UNITS = {
    't0': 'MJD', 't0_com': 'MJD', 't0_prim': 'MJD', 'tE': 'days',
    'u0_amp': 'θE', 'u0_amp_com': 'θE', 'beta': 'mas', 'beta_com': 'mas',
    'mL': 'Msun', 'mLp': 'Msun', 'mLs': 'Msun', 'mLt': 'Msun',
    'dL': 'pc', 'dS': 'pc', 'dL_dS': '', 'xS0_E': 'arcsec',
    'xS0_N': 'arcsec', 'muL_E': 'mas/yr', 'muL_N': 'mas/yr',
    'muS_E': 'mas/yr', 'muS_N': 'mas/yr', 'muRel_E': 'mas/yr',
    'muRel_N': 'mas/yr', 'piE_E': '', 'piE_N': '', 'piE_amp': '',
    'thetaE': 'mas', 'thetaE_amp': 'mas', 'log10_thetaE': 'log10(mas)',
    'piS': 'mas', 'piL': 'mas', 'piRel': 'mas', 'b_sff': '',
    'mag_src': 'mag', 'mag_base': 'mag', 'mag_src_pri': 'mag',
    'mag_src_sec': 'mag', 'dmag_Lp_Ls': 'mag', 'q': '', 'alpha': 'deg',
    'phi': 'deg', 'omega': 'deg', 'big_omega': 'deg', 'i': 'deg',
    'add_err': 'mag', 'mult_err': '', 'gamma': '',
}

# Derived quantities shown when the model has them and they are not fitted.
_DERIVED_PARAMS = ['tE', 'u0_amp', 'thetaE_amp', 'piE_amp', 'piE_E', 'piE_N',
                   'muRel_E', 'muRel_N', 'piS', 'piL', 'piRel', 'mL', 'dS']


def _filter_names(data, kind, n_sets):
    """
    Display names of the photometric or astrometric data sets.

    Parameters
    ----------
    data : dict
        BAGLE data dictionary (optional ``phot_data`` / ``ast_data``).
    kind : {'phot', 'ast'}
        Data-set kind.
    n_sets : int
        Number of data sets of that kind.

    Returns
    -------
    names : list of str
        One name per data set (``phot1``, ... when unlabeled).
    """
    names = data.get(kind + '_data')
    if isinstance(names, (list, tuple, np.ndarray)) and len(names) == n_sets:
        return [str(name) for name in names]

    return [kind + str(i + 1) for i in range(n_sets)]


def _obs_location(mod, filt_idx):
    """
    Observer of one model filter (``'earth'`` when not set).

    Parameters
    ----------
    mod : model object
        BAGLE model.
    filt_idx : int
        Model filter index.

    Returns
    -------
    obs : str
        Observer name.
    """
    obs = getattr(mod, 'obsLocation', 'earth')
    if isinstance(obs, (list, tuple, np.ndarray)):
        obs = obs[filt_idx] if filt_idx < len(obs) else obs[0]

    return str(obs)


def _model_times(t_data, obs, n_times=1500, margin=0.08):
    """
    Dense model times over the data span, inside the observer ephemeris.

    Parameters
    ----------
    t_data : ndarray
        Data times (MJD); several data sets may be concatenated.
    obs : str
        Observer; finite-coverage observers (Gaia, JWST, ...) are clipped
        to their JPL Horizons range.
    n_times : int, optional
        Number of model times.
    margin : float, optional
        Fractional margin on each side of the data span.

    Returns
    -------
    t_mod : ndarray, shape (n_times,)
        Model times (MJD).
    """
    from bagle import model_fitter as mf

    # Data span plus a margin (at least a few days).
    t_lo, t_hi = np.min(t_data), np.max(t_data)
    pad = max(margin * (t_hi - t_lo), 5.0)
    start, stop = t_lo - pad, t_hi + pad

    # Clip to the observer's ephemeris (looked up once, cached).
    key = next((o for o in mf._FINITE_EPHEM_OBSERVERS
                if o.casefold() == obs.casefold()), None)
    if key is not None:
        min_mjd, max_mjd = mf._observer_mjd_range(key)
        if min_mjd is not None and max_mjd is not None:
            start = max(start, min_mjd + 3)
            stop = min(stop, max_mjd - 3)
            start, stop = min(start, t_lo), max(stop, t_hi)

    return np.linspace(start, stop, n_times)


def _baseline_mag(mod, filt_idx):
    """
    Unlensed (baseline) magnitude of one filter.

    Parameters
    ----------
    mod : model object
        BAGLE model.
    filt_idx : int
        Model filter index.

    Returns
    -------
    mag_base : float or None
        Baseline magnitude, or None when the model does not expose it.
    """
    # Models that store it directly.
    if hasattr(mod, 'mag_base'):
        return float(np.atleast_1d(mod.mag_base)[filt_idx])

    # Source magnitude and source flux fraction: F_base = F_src / b_sff.
    if hasattr(mod, 'mag_src') and hasattr(mod, 'b_sff'):
        mag_src = float(np.atleast_1d(mod.mag_src)[filt_idx])
        b_sff = float(np.atleast_1d(mod.b_sff)[filt_idx])
        return mag_src + 2.5 * np.log10(b_sff)

    return None


def _scan_frame(pos, scan_angle):
    """
    East / North positions rotated into the Gaia scan frame.

    Parameters
    ----------
    pos : ndarray, shape (N, 2)
        East / North positions.
    scan_angle : ndarray, shape (N,)
        Scan angle per epoch (degrees).

    Returns
    -------
    along : ndarray, shape (N,)
        Along-scan positions.
    """
    from bagle import frame_convert

    along, _across = frame_convert.convert_astrometry_to_scan_frame(
        pos[:, 0], pos[:, 1], scan_angle)

    return along


def _along_scan_sky_points(mod, data, ast_idx, filt_idx):
    """
    On-sky positions and error segments for 1-D along-scan data.

    Each point keeps the measured along-scan coordinate and takes the
    cross-scan coordinate from the model at the same epoch. The error bar
    is a segment of +-1 sigma along the scan direction.

    Parameters
    ----------
    mod : model object
        BAGLE model with ``astrometryFlag``.
    data : dict
        BAGLE data dictionary with ``t_ast<n>``, ``xpos<n>`` (along-scan,
        arcsec), ``xpos_err<n>`` and ``scan_angle<n>`` (degrees).
    ast_idx : int
        Astrometric data-set index.
    filt_idx : int
        Model filter of this data set.

    Returns
    -------
    x, y : ndarray, shape (N,)
        East and North positions of the points (mas).
    seg : ndarray, shape (N, 2, 2)
        Error-bar end points, ``seg[i] = [[x0, y0], [x1, y1]]`` (mas).

    Notes
    -----
    In ``frame_convert.convert_astrometry_to_scan_frame`` the along-scan
    coordinate is ``w = x sin(theta) + y cos(theta)``, so the along-scan
    unit vector in (East, North) is ``(sin(theta), cos(theta))``. Moving
    the model position along it by ``w_obs - w_model`` gives a point with
    the observed ``w`` and the model's cross-scan ``z``.
    """
    n = str(ast_idx + 1)
    t = data['t_ast' + n]

    # Model East / North at the data epochs. Shape: [N_times, 2], mas.
    pos_at = np.asarray(mod.get_astrometry(t, filt_idx)) * 1e3

    # Along-scan unit vector per epoch. Shape: [N_times, 2].
    theta = np.deg2rad(np.asarray(data['scan_angle' + n], dtype=float))
    a_hat = np.column_stack([np.sin(theta), np.cos(theta)])

    # Observed minus model along-scan offset (mas). Shape: [N_times].
    w_obs = np.asarray(data['xpos' + n], dtype=float) * 1e3
    w_mod = _scan_frame(pos_at, data['scan_angle' + n])
    dw = w_obs - w_mod

    # Shift the model position along the scan direction only.
    pts = pos_at + dw[:, None] * a_hat

    # Error segments: +-1 sigma along the scan direction.
    # Shape of half: [N_times, 2]; seg: [N_times, 2, 2].
    err = np.asarray(data['xpos_err' + n], dtype=float) * 1e3
    half = err[:, None] * a_hat
    seg = np.stack([pts - half, pts + half], axis=1)

    return pts[:, 0], pts[:, 1], seg


def _mark_t0(ax, mod, label=True):
    """
    Dotted vertical line at the model's t0.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Time axis.
    mod : model object
        BAGLE model (``t0`` or ``t0_com``).
    label : bool, optional
        Write "t0" at the top of the line.

    Returns
    -------
    None
    """
    t0 = getattr(mod, 't0', getattr(mod, 't0_com', None))
    if t0 is None:
        return None

    t0 = float(np.atleast_1d(t0)[0])
    ax.axvline(t0, color=_INPUT_COLOR, ls=':', lw=1, zorder=0)
    if label:
        ax.text(t0, 0.98, ' $t_0$', transform=ax.get_xaxis_transform(),
                ha='left', va='top', fontsize=8, color=_INPUT_COLOR)

    return None


def plot_event_photometry(mod, data, input_model=None, phot_sets=None,
                          align_baselines=True, xlim=None, title=None):
    """
    Light curves of all photometric data sets with the model and residuals.

    Every filter is drawn in its own colour and marker symbol on one
    panel. With
    ``align_baselines``, each filter is shifted by its baseline magnitude
    difference from the first filter, so all light curves share one
    baseline (the shift is given in the legend). The lower panel shows
    data minus model, a grey band of +-1 median uncertainty, and chi^2/N
    per filter.

    Parameters
    ----------
    mod : model object
        BAGLE model with ``photometryFlag``.
    data : dict
        BAGLE data dictionary (``t_phot<n>``, ``mag<n>``, ``mag_err<n>``).
    input_model : model object, optional
        Comparison model, drawn dashed.
    phot_sets : list of int, optional
        Photometric data-set indices to draw (default all).
    align_baselines : bool, optional
        Shift filters onto the first filter's baseline.
    xlim : tuple of float, optional
        Time range (MJD); default is the data span plus a margin.
    title : str, optional
        Figure title (default: model class name).

    Returns
    -------
    fig : matplotlib.figure.Figure
        Two-panel figure (light curves, residuals).
    """
    n_phot = _count_data_sets(data, 't_phot')
    names = _filter_names(data, 'phot', n_phot)
    sets = list(range(n_phot)) if phot_sets is None else list(phot_sets)

    with plt.rc_context(_EVENT_STYLE):
        fig, (ax, axr) = plt.subplots(
            2, 1, figsize=(7.5, 6.0), sharex=True,
            gridspec_kw={'height_ratios': [3, 1.2], 'hspace': 0.05})

        # Reference baseline (first drawn filter) for the alignment.
        base_ref = _baseline_mag(mod, sets[0]) if align_baselines else None
        sigma_all = []

        for k, i in enumerate(sets):
            color = _EVENT_COLORS[k % len(_EVENT_COLORS)]
            marker = _EVENT_MARKERS[i % len(_EVENT_MARKERS)]
            n = str(i + 1)
            t, mag, err = data['t_phot' + n], data['mag' + n], data['mag_err' + n]

            # Baseline shift onto the reference filter.
            shift = 0.0
            base = _baseline_mag(mod, i) if align_baselines else None
            if base_ref is not None and base is not None:
                shift = base_ref - base
            label = names[i]
            if abs(shift) > 1e-3:
                label += f' ({shift:+.2f} mag)'

            # Model on a dense grid over this filter's span, and at the data.
            t_mod = _model_times(t, _obs_location(mod, i))
            mag_mod = np.asarray(mod.get_photometry(t_mod, i))
            mag_at = np.asarray(mod.get_photometry(t, i))
            resid = mag - mag_at
            chi2 = np.nansum((resid / err) ** 2)

            ax.errorbar(t, mag + shift, yerr=err, fmt=marker, ms=3, color=color,
                        ecolor=color, elinewidth=0.7, alpha=0.75,
                        label=label)
            ax.plot(t_mod, mag_mod + shift, color=color, lw=1.4, zorder=5)
            if input_model is not None:
                mag_in = np.asarray(input_model.get_photometry(t_mod, i))
                ax.plot(t_mod, mag_in + shift, color=_INPUT_COLOR, ls='--',
                        lw=1.1, zorder=4)

            axr.errorbar(t, resid, yerr=err, fmt=marker, ms=2.5, color=color,
                         ecolor=color, elinewidth=0.6, alpha=0.7,
                         label=f'{names[i]}: $\\chi^2/N$ = {chi2 / t.size:.2f}')
            sigma_all.append(np.median(err))

        # Magnitudes: bright up. Model and comparison in the legend.
        ax.invert_yaxis()
        ax.plot([], [], color=_MODEL_COLOR, label='model')
        if input_model is not None:
            ax.plot([], [], color=_INPUT_COLOR, ls='--', label='input model')
        ylab = 'Magnitude'
        if len(sets) == 1:
            ylab = f'{names[sets[0]]} (mag)'
        elif align_baselines:
            ylab = f'Magnitude (on {names[sets[0]]} baseline)'
        ax.set_ylabel(ylab)
        ax.legend(loc='best', ncol=1 + len(sets) // 4)
        ax.set_title(title or type(mod).__name__)
        _mark_t0(ax, mod)

        # Residuals: zero line, +-1 median sigma band, chi^2/N per filter.
        sig = float(np.median(sigma_all))
        axr.axhspan(-sig, sig, color='0.85', zorder=0)
        axr.axhline(0.0, color=_MODEL_COLOR, lw=0.8)
        axr.invert_yaxis()
        axr.set_ylabel('Data − model\n(mag)')
        axr.set_xlabel('Time (MJD)')
        axr.legend(loc='upper left', fontsize=7.5, ncol=min(len(sets), 3))
        _mark_t0(axr, mod, label=False)
        if xlim is not None:
            axr.set_xlim(xlim)

    return fig


def plot_event_astrometry_sky(mod, data, ast_idx=0, input_model=None,
                              filt_idx=None, cmap='viridis', title=None):
    """
    Astrometry on the sky, with points coloured by time.

    Draws the lensed model track, the unlensed source track (dashed), the
    data with thin translucent error bars coloured by observation time, and
    marks t0 on the model track. East is to the left.

    Gaia along-scan data (``scan_angle<n>``, no ``ypos<n>``) only measures
    one coordinate. Each such point is drawn at its measured along-scan
    position and the model's cross-scan position at that epoch, with an
    error bar along the scan direction only (see
    ``_along_scan_sky_points``).

    Parameters
    ----------
    mod : model object
        BAGLE model with ``astrometryFlag``.
    data : dict
        BAGLE data dictionary.
    ast_idx : int, optional
        Astrometric data-set index.
    input_model : model object, optional
        Comparison model, drawn dashed grey.
    filt_idx : int, optional
        Model filter of this data set (default from ``phot_data`` /
        ``ast_data``).
    cmap : str, optional
        Colour map for the observation times.
    title : str, optional
        Axes title.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    n_phot = _count_data_sets(data, 't_phot')
    n_ast = _count_data_sets(data, 't_ast')
    if filt_idx is None:
        filt_idx = _ast_filter_indices(data, n_phot, n_ast)[ast_idx]
    n = str(ast_idx + 1)
    t = data['t_ast' + n]
    along_scan = data.get('scan_angle' + n) is not None

    with plt.rc_context(_EVENT_STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 5.6))

        # Model tracks over the data span (arcsec -> mas).
        t_mod = _model_times(t, _obs_location(mod, filt_idx))
        pos_mod = np.asarray(mod.get_astrometry(t_mod, filt_idx)) * 1e3
        pos_src = np.asarray(mod.get_astrometry_unlensed(t_mod, filt_idx)) * 1e3
        ax.plot(pos_src[:, 0], pos_src[:, 1], color=_INPUT_COLOR, ls='--',
                lw=1.0, label='unlensed source')
        ax.plot(pos_mod[:, 0], pos_mod[:, 1], color=_MODEL_COLOR, lw=1.4,
                label='model (lensed)', zorder=5)
        if input_model is not None:
            pos_in = np.asarray(input_model.get_astrometry(t_mod, filt_idx)) * 1e3
            ax.plot(pos_in[:, 0], pos_in[:, 1], color='#56B4E9', ls='--',
                    lw=1.1, label='input model')

        # t0 on the model track.
        t0 = getattr(mod, 't0', getattr(mod, 't0_com', None))
        if t0 is not None:
            p0 = np.asarray(mod.get_astrometry(np.atleast_1d(float(
                np.atleast_1d(t0)[0])), filt_idx)) * 1e3
            ax.plot(p0[:, 0], p0[:, 1], marker='*', ms=13, color='#E69F00',
                    mec=_MODEL_COLOR, mew=0.6, ls='none', zorder=7,
                    label='$t_0$')

        if along_scan:
            # 1-D data: along-scan from the data, cross-scan from the model.
            x, y, seg = _along_scan_sky_points(mod, data, ast_idx, filt_idx)

            # Error bars only along the scan direction.
            # (darker than the 2-D bars: they are short and only 1-D).
            ax.add_collection(LineCollection(seg, colors='0.25', linewidths=1.0,
                                             alpha=0.7, zorder=7))
            data_label = 'data (cross-scan from model)'
            marker_size = 9
        else:
            # 2-D data: thin translucent error bars in both directions.
            x = data['xpos' + n] * 1e3
            y = data['ypos' + n] * 1e3
            xe = data['xpos_err' + n] * 1e3
            ye = data['ypos_err' + n] * 1e3
            ax.errorbar(x, y, xerr=xe, yerr=ye, fmt='none', ecolor='0.4',
                        elinewidth=0.7, alpha=0.35, zorder=2)
            data_label = 'data'
            marker_size = 16

        # Points coloured by observation time.
        sc = ax.scatter(x, y, c=t, cmap=cmap, s=marker_size, edgecolors='k',
                        linewidths=0.3, zorder=6, label=data_label)
        cb = fig.colorbar(sc, ax=ax, pad=0.02)
        cb.set_label('Time (MJD)')

        # East to the left, equal scales.
        ax.invert_xaxis()
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel(r'$\Delta\alpha^*$ (mas)')
        ax.set_ylabel(r'$\Delta\delta$ (mas)')
        ax.legend(loc='best')
        ax.set_title(title or f'{_filter_names(data, "ast", n_ast)[ast_idx]}: on sky')

    return fig


def plot_event_astrometry_time(mod, data, ast_idx=0, input_model=None,
                               filt_idx=None, remove_pm=True, title=None):
    """
    Astrometry against time, with residual panels.

    East and North (or along-scan for Gaia 1-D data) in columns. With
    ``remove_pm`` the source's linear proper motion
    (``get_astrometry_unlensed_noparallax``) is subtracted from data and
    model, leaving parallax and the lensing shift visible.

    Parameters
    ----------
    mod : model object
        BAGLE model with ``astrometryFlag``.
    data : dict
        BAGLE data dictionary.
    ast_idx : int, optional
        Astrometric data-set index.
    input_model : model object, optional
        Comparison model, drawn dashed.
    filt_idx : int, optional
        Model filter of this data set.
    remove_pm : bool, optional
        Subtract the source's linear proper motion.
    title : str, optional
        Figure title.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    n_phot = _count_data_sets(data, 't_phot')
    n_ast = _count_data_sets(data, 't_ast')
    if filt_idx is None:
        filt_idx = _ast_filter_indices(data, n_phot, n_ast)[ast_idx]
    n = str(ast_idx + 1)
    t = data['t_ast' + n]
    scan = data.get('scan_angle' + n)
    color = _EVENT_COLORS[ast_idx % len(_EVENT_COLORS)]

    # Model on a dense grid, at the data, and the linear motion removed.
    t_mod = _model_times(t, _obs_location(mod, filt_idx))
    pos_mod = np.asarray(mod.get_astrometry(t_mod, filt_idx))
    pos_at = np.asarray(mod.get_astrometry(t, filt_idx))
    lin_mod = lin_at = 0.0
    if remove_pm and hasattr(mod, 'get_astrometry_unlensed_noparallax'):
        lin_mod = np.asarray(mod.get_astrometry_unlensed_noparallax(t_mod, filt_idx))
        lin_at = np.asarray(mod.get_astrometry_unlensed_noparallax(t, filt_idx))
    pos_in = None
    if input_model is not None:
        pos_in = np.asarray(input_model.get_astrometry(t_mod, filt_idx)) - lin_mod

    # Columns: (label, data, error, model curve, model at data, input).
    cols = []
    if scan is None:
        for k, lab in enumerate([r'$\Delta\alpha^*$', r'$\Delta\delta$']):
            key = 'xpos' if k == 0 else 'ypos'
            obs = data[key + n] - (lin_at[:, k] if remove_pm and np.ndim(lin_at) else 0.0)
            cols.append((lab, obs, data[key + '_err' + n],
                         (pos_mod - lin_mod)[:, k], pos_at[:, k] - (
                             lin_at[:, k] if np.ndim(lin_at) else 0.0),
                         None if pos_in is None else pos_in[:, k]))
    else:
        # Along-scan: rotate data-time quantities with the data scan
        # angles. The dense model curve is drawn at the data times only.
        lin_scan = _scan_frame(lin_at, scan) if np.ndim(lin_at) else 0.0
        model_scan = _scan_frame(pos_at, scan) - lin_scan
        cols.append(('along-scan', data['xpos' + n] - lin_scan,
                     data['xpos_err' + n], None, model_scan, None))

    pm_note = ' − linear PM' if remove_pm else ''
    with plt.rc_context(_EVENT_STYLE):
        fig, axes = plt.subplots(
            2, len(cols), figsize=(5.0 * len(cols) + 1.0, 5.6), sharex=True,
            squeeze=False,
            gridspec_kw={'height_ratios': [2.6, 1.1], 'hspace': 0.05,
                         'wspace': 0.32})

        for c, (lab, obs, err, curve, at, inp) in enumerate(cols):
            ax, axr = axes[0, c], axes[1, c]
            ax.errorbar(t, obs * 1e3, yerr=err * 1e3, fmt='o', ms=3,
                        color=color, elinewidth=0.7, alpha=0.75, label='data')
            if curve is not None:
                ax.plot(t_mod, curve * 1e3, color=_MODEL_COLOR, label='model')
            else:
                # Each epoch has its own scan angle: model points only.
                ax.plot(t, at * 1e3, color=_MODEL_COLOR, marker='_', ms=9,
                        mew=1.5, ls='none', label='model (at data)')
            if inp is not None:
                ax.plot(t_mod, inp * 1e3, color=_INPUT_COLOR, ls='--',
                        label='input model')
            ax.set_ylabel(f'{lab}{pm_note} (mas)')
            _mark_t0(ax, mod)
            if c == 0:
                ax.legend(loc='best')

            # Residuals with the median-uncertainty band and chi^2/N.
            resid = (obs - at) * 1e3
            chi2n = np.nansum((resid / (err * 1e3)) ** 2) / t.size
            sig = float(np.median(err)) * 1e3
            axr.axhspan(-sig, sig, color='0.85', zorder=0)
            axr.axhline(0.0, color=_MODEL_COLOR, lw=0.8)
            axr.errorbar(t, resid, yerr=err * 1e3, fmt='o', ms=2.5,
                         color=color, elinewidth=0.6, alpha=0.7)
            axr.text(0.02, 0.92, f'$\\chi^2/N$ = {chi2n:.2f}',
                     transform=axr.transAxes, va='top', fontsize=8)
            axr.set_ylabel('Data − model\n(mas)')
            axr.set_xlabel('Time (MJD)')
            _mark_t0(axr, mod, label=False)

        fig.suptitle(title or f'{_filter_names(data, "ast", n_ast)[ast_idx]}: '
                     'astrometry vs. time', y=0.99)

    return fig


def _frame_offset(mod, filt_idx, ref_filt_idx):
    """
    Positional offset that moves one filter's astrometry into another's frame.

    Each filter has its own astrometric origin ``xS0[filt_idx]``, and every
    astrometric output of the model (source, lens, centroid) for that filter
    contains it additively. Adding ``xS0[ref] - xS0[filt]`` to a data set
    and its model therefore puts both in the reference filter's frame.

    Parameters
    ----------
    mod : model object
        BAGLE model (``xS0`` of shape (n_filters, 2), or (2,) for one
        shared origin).
    filt_idx : int
        Model filter of the data set to move.
    ref_filt_idx : int
        Model filter whose frame is the reference.

    Returns
    -------
    offset : ndarray, shape (2,)
        East / North offset to add (mas).

    Notes
    -----
    Only the constant origin is used. A per-filter reference-frame
    parallax (``pi_ref_frame``) is not removed.
    """
    xS0 = np.asarray(getattr(mod, 'xS0', np.zeros(2)), dtype=float)

    # One shared origin (or none): all filters are in the same frame.
    if xS0.ndim < 2:
        return np.zeros(2)

    # Difference of the two origins, arcsec -> mas.
    offset = (xS0[ref_filt_idx] - xS0[filt_idx]) * 1e3

    return offset


def _ast_set_points(mod, data, ast_idx, filt_idx):
    """
    Data points, errors and model values of one astrometric data set.

    Two-dimensional data are returned as measured. Gaia along-scan data
    (``scan_angle<n>``, no ``ypos<n>``) are placed on the sky at the
    measured along-scan and the model's cross-scan position (see
    ``_along_scan_sky_points``), with the along-scan error projected on
    East and North.

    Parameters
    ----------
    mod : model object
        BAGLE model with ``astrometryFlag``.
    data : dict
        BAGLE data dictionary.
    ast_idx : int
        Astrometric data-set index.
    filt_idx : int
        Model filter of this data set.

    Returns
    -------
    pts : dict
        ``t`` (N,), ``pos`` (N, 2) data East / North (mas), ``err`` (N, 2)
        East / North error-bar half lengths (mas), ``model_at`` (N, 2)
        model at the data (mas), ``seg`` (N, 2, 2) along-scan error
        segments or None, ``along_scan`` (bool), ``chi2`` (float) and
        ``n_meas`` (number of measured coordinates).
    """
    n = str(ast_idx + 1)
    t = np.asarray(data['t_ast' + n], dtype=float)

    # Model East / North at the data epochs. Shape: [N_times, 2], mas.
    model_at = np.asarray(mod.get_astrometry(t, filt_idx)) * 1e3

    along_scan = data.get('scan_angle' + n) is not None
    if along_scan:
        # Measured along-scan, model cross-scan; error along scan only.
        x, y, seg = _along_scan_sky_points(mod, data, ast_idx, filt_idx)
        pos = np.column_stack([x, y])

        # Projection of the +-1 sigma segment on East and North.
        # Shape of half: [N_times, 2].
        half = 0.5 * (seg[:, 1, :] - seg[:, 0, :])
        err = np.abs(half)

        # chi^2 of the along-scan residuals (the only measured coordinate).
        sig = np.asarray(data['xpos_err' + n], dtype=float) * 1e3
        dw = np.linalg.norm(pos - model_at, axis=1)
        chi2 = float(np.nansum((dw / sig) ** 2))
        n_meas = t.size
    else:
        # Measured East / North with their errors (arcsec -> mas).
        pos = np.column_stack([data['xpos' + n], data['ypos' + n]]) * 1e3
        err = np.column_stack([data['xpos_err' + n], data['ypos_err' + n]]) * 1e3
        seg = None
        chi2 = float(np.nansum(((pos - model_at) / err) ** 2))
        n_meas = 2 * t.size

    pts = dict(t=t, pos=pos, err=err, model_at=model_at, seg=seg,
               along_scan=along_scan, chi2=chi2, n_meas=n_meas)

    return pts


def _joint_ast_setup(mod, data, ast_sets, align_frames):
    """
    Data sets, filters, names, colours and frame offsets for joint plots.

    Parameters
    ----------
    mod : model object
        BAGLE model.
    data : dict
        BAGLE data dictionary.
    ast_sets : list of int or None
        Astrometric data-set indices (default all). The first is the
        reference frame.
    align_frames : bool
        Compute offsets into the reference frame (else zero).

    Returns
    -------
    sets : list of dict
        One per data set: ``idx``, ``filt``, ``name``, ``color``,
        ``marker`` (matplotlib marker), ``offset`` (2,) mas.
    ref_filt : int
        Model filter of the reference data set.
    """
    n_phot = _count_data_sets(data, 't_phot')
    n_ast = _count_data_sets(data, 't_ast')
    filt = _ast_filter_indices(data, n_phot, n_ast)
    names = _filter_names(data, 'ast', n_ast)
    idx = list(range(n_ast)) if ast_sets is None else list(ast_sets)
    ref_filt = filt[idx[0]]

    sets = []
    for j in idx:
        # Colour by model filter, so a filter matches the light curve.
        color = _EVENT_COLORS[filt[j] % len(_EVENT_COLORS)]
        marker = _EVENT_MARKERS[filt[j] % len(_EVENT_MARKERS)]
        offset = (_frame_offset(mod, filt[j], ref_filt) if align_frames
                  else np.zeros(2))
        sets.append(dict(idx=j, filt=filt[j], name=names[j], color=color,
                         marker=marker,
                         offset=offset))

    return sets, ref_filt


def _offset_label(name, offset):
    """
    Legend label with the frame offset, when it is not zero.

    Parameters
    ----------
    name : str
        Data-set name.
    offset : ndarray, shape (2,)
        East / North offset (mas).

    Returns
    -------
    label : str
    """
    if np.max(np.abs(offset)) < 1e-3:
        return name

    return f'{name} (shifted {offset[0]:+.2f} E, {offset[1]:+.2f} N mas)'


def plot_event_astrometry_joint_sky(mod, data, ast_sets=None, align_frames=True,
                                    input_model=None, title=None):
    """
    All astrometric data sets on one sky panel, in one reference frame.

    The joint version of ``plot_event_astrometry_sky``, e.g. for Keck or
    HST data with Gaia data. Each data set and its model are shifted by
    the difference of the filters' astrometric origins,
    ``xS0[ref] - xS0[filt]``, into the frame of the first data set (the
    offset is given in the legend). Each data set has its own colour and
    marker symbol (those of its filter in the light curve) and its own
    model track; the
    unlensed source of the reference filter is dashed and t0 is starred.

    Gaia along-scan points are drawn as open symbols at the measured
    along-scan and the model's cross-scan position, with error bars along
    the scan direction only.

    Parameters
    ----------
    mod : model object
        BAGLE model with ``astrometryFlag``.
    data : dict
        BAGLE data dictionary.
    ast_sets : list of int, optional
        Astrometric data-set indices to draw (default all). The first one
        sets the reference frame.
    align_frames : bool, optional
        Shift data sets into the reference frame.
    input_model : model object, optional
        Comparison model, drawn dashed grey for each data set (shifted by
        the same offsets).
    title : str, optional
        Axes title.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    sets, ref_filt = _joint_ast_setup(mod, data, ast_sets, align_frames)

    with plt.rc_context(_EVENT_STYLE):
        fig, ax = plt.subplots(figsize=(6.8, 5.8))

        # Unlensed source of the reference filter over all data (mas).
        t_all = np.concatenate([data['t_ast' + str(s['idx'] + 1)] for s in sets])
        t_src = _model_times(t_all, _obs_location(mod, ref_filt))
        pos_src = np.asarray(mod.get_astrometry_unlensed(t_src, ref_filt)) * 1e3
        ax.plot(pos_src[:, 0], pos_src[:, 1], color=_INPUT_COLOR, ls='--',
                lw=1.0, label='unlensed source')

        # Legend proxies for the model lines (drawn per data set below).
        ax.plot([], [], color=_MODEL_COLOR, label='model (lensed)')
        if input_model is not None:
            ax.plot([], [], color=_INPUT_COLOR, ls='--', lw=1.0,
                    label='input model')

        for s in sets:
            n = str(s['idx'] + 1)
            off = s['offset']

            # This data set's model track, over its own span, shifted.
            t_mod = _model_times(data['t_ast' + n], _obs_location(mod, s['filt']))
            pos_mod = np.asarray(mod.get_astrometry(t_mod, s['filt'])) * 1e3 + off
            ax.plot(pos_mod[:, 0], pos_mod[:, 1], color=s['color'], lw=1.4,
                    zorder=5)
            if input_model is not None:
                pos_in = (np.asarray(input_model.get_astrometry(t_mod, s['filt']))
                          * 1e3 + off)
                ax.plot(pos_in[:, 0], pos_in[:, 1], color=_INPUT_COLOR, ls='--',
                        lw=1.0, zorder=4)

            # Data, shifted by the same offset.
            pts = _ast_set_points(mod, data, s['idx'], s['filt'])
            pos = pts['pos'] + off
            label = _offset_label(s['name'], off)
            if pts['along_scan']:
                # Error bars along the scan direction only; open markers
                # (the cross-scan position is the model's).
                ax.add_collection(LineCollection(pts['seg'] + off,
                                                 colors=s['color'],
                                                 linewidths=1.0, alpha=0.7,
                                                 zorder=6))
                ax.plot(pos[:, 0], pos[:, 1], s['marker'], ms=4, mfc='white',
                        mec=s['color'], mew=0.9, zorder=7,
                        label=label + ', along-scan')
            else:
                ax.errorbar(pos[:, 0], pos[:, 1], xerr=pts['err'][:, 0],
                            yerr=pts['err'][:, 1], fmt=s['marker'], ms=4,
                            color=s['color'], ecolor=s['color'],
                            elinewidth=0.8, alpha=0.8, zorder=7, label=label)

        # t0 on the reference model track.
        t0 = getattr(mod, 't0', getattr(mod, 't0_com', None))
        if t0 is not None:
            p0 = np.asarray(mod.get_astrometry(np.atleast_1d(float(
                np.atleast_1d(t0)[0])), ref_filt)) * 1e3
            ax.plot(p0[:, 0], p0[:, 1], marker='*', ms=13, color='#E69F00',
                    mec=_MODEL_COLOR, mew=0.6, ls='none', zorder=8,
                    label='$t_0$')

        # East to the left, equal scales.
        ax.invert_xaxis()
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel(r'$\Delta\alpha^*$ (mas)')
        ax.set_ylabel(r'$\Delta\delta$ (mas)')
        ax.legend(loc='best', fontsize=7.5)
        ax.set_title(title or f'Astrometry on sky ({sets[0]["name"]} frame)')

    return fig


def plot_event_astrometry_joint_time(mod, data, ast_sets=None, align_frames=True,
                                     input_model=None, remove_pm=True, title=None):
    """
    All astrometric data sets against time, East and North, in one frame.

    The joint version of ``plot_event_astrometry_time``. Data sets and
    models are shifted into the frame of the first data set as in
    ``plot_event_astrometry_joint_sky``. With ``remove_pm`` the linear
    (no-parallax) motion of the reference filter is subtracted from all
    of them. Lower panels show data minus model, with chi^2/N per data set.

    Each data set has its own colour and marker symbol. Gaia along-scan
    points (open symbols) are at the measured along-scan
    and the model's cross-scan position; their error bars are the
    along-scan error projected on East (sigma |sin theta|) and North
    (sigma |cos theta|), and their chi^2 uses the along-scan residual only.

    Parameters
    ----------
    mod : model object
        BAGLE model with ``astrometryFlag``.
    data : dict
        BAGLE data dictionary.
    ast_sets : list of int, optional
        Astrometric data-set indices to draw (default all). The first one
        sets the reference frame.
    align_frames : bool, optional
        Shift data sets into the reference frame.
    input_model : model object, optional
        Comparison model, drawn dashed grey.
    remove_pm : bool, optional
        Subtract the reference filter's linear proper motion.
    title : str, optional
        Figure title.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    sets, ref_filt = _joint_ast_setup(mod, data, ast_sets, align_frames)

    def linear(t):
        # Reference filter's linear motion (mas), or zero. Shape: [N, 2].
        if remove_pm and hasattr(mod, 'get_astrometry_unlensed_noparallax'):
            return np.asarray(mod.get_astrometry_unlensed_noparallax(
                t, ref_filt)) * 1e3
        return np.zeros((np.size(t), 2))

    pm_note = ' − linear PM' if remove_pm else ''
    labels = [r'$\Delta\alpha^*$', r'$\Delta\delta$']

    with plt.rc_context(_EVENT_STYLE):
        fig, axes = plt.subplots(
            2, 2, figsize=(11.0, 5.8), sharex=True,
            gridspec_kw={'height_ratios': [2.6, 1.1], 'hspace': 0.05,
                         'wspace': 0.28})

        sig_all = []
        for s in sets:
            n = str(s['idx'] + 1)
            off = s['offset']
            pts = _ast_set_points(mod, data, s['idx'], s['filt'])
            t = pts['t']

            # Model over this data set's span, shifted, linear motion removed.
            t_mod = _model_times(t, _obs_location(mod, s['filt']))
            curve = (np.asarray(mod.get_astrometry(t_mod, s['filt'])) * 1e3
                     + off - linear(t_mod))
            curve_in = None
            if input_model is not None:
                curve_in = (np.asarray(input_model.get_astrometry(
                    t_mod, s['filt'])) * 1e3 + off - linear(t_mod))

            # Data and model at the data, in the same frame.
            lin_at = linear(t)
            obs = pts['pos'] + off - lin_at
            resid = pts['pos'] - pts['model_at']
            label = _offset_label(s['name'], off)
            if pts['along_scan']:
                label += ', along-scan'
            marker = dict(mfc='white', mec=s['color'], mew=0.9) \
                if pts['along_scan'] else {}

            for k in range(2):
                ax, axr = axes[0, k], axes[1, k]
                ax.errorbar(t, obs[:, k], yerr=pts['err'][:, k],
                            fmt=s['marker'], ms=4, color=s['color'], ecolor=s['color'],
                            elinewidth=0.7, alpha=0.85, zorder=3,
                            label=label if k == 0 else None, **marker)
                ax.plot(t_mod, curve[:, k], color=s['color'], lw=1.3, zorder=4)
                if curve_in is not None:
                    ax.plot(t_mod, curve_in[:, k], color=_INPUT_COLOR, ls='--',
                            lw=1.0, zorder=2)
                axr.errorbar(t, resid[:, k], yerr=pts['err'][:, k],
                             fmt=s['marker'], ms=3, color=s['color'], ecolor=s['color'],
                             elinewidth=0.6, alpha=0.8,
                             label=(f"{s['name']}: $\\chi^2/N$ = "
                                    f"{pts['chi2'] / pts['n_meas']:.2f}"
                                    if k == 0 else None), **marker)
            sig_all.append(np.median(pts['err'][pts['err'] > 0]))

        # Axes: labels, t0, residual band, legends.
        sig = float(np.median(sig_all))
        for k in range(2):
            ax, axr = axes[0, k], axes[1, k]
            ax.set_ylabel(f'{labels[k]}{pm_note} (mas)')
            _mark_t0(ax, mod)
            axr.axhspan(-sig, sig, color='0.85', zorder=0)
            axr.axhline(0.0, color=_MODEL_COLOR, lw=0.8)
            axr.set_xlabel('Time (MJD)')
            _mark_t0(axr, mod, label=False)
        axes[1, 0].set_ylabel('Data − model\n(mas)')
        axes[0, 0].plot([], [], color=_MODEL_COLOR, label='model')
        if input_model is not None:
            axes[0, 0].plot([], [], color=_INPUT_COLOR, ls='--', label='input model')
        axes[0, 0].legend(loc='best', fontsize=7.5)
        # chi^2/N per data set, on a translucent box over the residuals.
        axes[1, 0].legend(loc='upper left', fontsize=7, ncol=min(len(sets), 3),
                          frameon=True, framealpha=0.85, edgecolor='none')

        fig.suptitle(title or f'Astrometry vs. time ({sets[0]["name"]} frame)',
                     y=0.99)

    return fig


def _param_value(mod, pname):
    """
    Value of one parameter from a model (E / N components split).

    Parameters
    ----------
    mod : model object
        BAGLE model.
    pname : str
        Parameter name as in ``fitter_param_names``.

    Returns
    -------
    value : float or ndarray or None
        Value (per filter for filter-indexed names); None if missing.
    """
    # Direct attribute (scalars and per-filter arrays).
    if hasattr(mod, pname):
        return getattr(mod, pname)

    # East / North components of a vector attribute (e.g. muS_E).
    if pname.endswith(('_E', '_N')) and hasattr(mod, pname[:-2]):
        vec = np.atleast_1d(getattr(mod, pname[:-2]))
        return vec[0] if pname.endswith('_E') else vec[1]

    # Einstein radius.
    if pname in ('thetaE', 'log10_thetaE') and hasattr(mod, 'thetaE_amp'):
        th = float(mod.thetaE_amp)
        return np.log10(th) if pname == 'log10_thetaE' else th

    return None


def _param_unit(mod, pname):
    """
    Unit string of a parameter (class-dependent for sep and radiusS).

    Parameters
    ----------
    mod : model object
        BAGLE model.
    pname : str
        Parameter name.

    Returns
    -------
    unit : str
        Unit, or ``''`` when dimensionless or unknown.
    """
    astrometric = bool(getattr(mod, 'astrometryFlag', False))
    if pname in _PARAM_UNITS:
        return _PARAM_UNITS[pname]

    # Strip a filter index (b_sff1 -> b_sff).
    base = pname.rstrip('0123456789')
    if base in ('sep', 'sepL', 'sepS'):
        return 'mas' if astrometric else 'θE'
    if base.startswith('radiusS'):
        return 'arcsec' if astrometric else 'θE'

    return _PARAM_UNITS.get(base, '')


def event_parameter_rows(mod, data=None):
    """
    Rows of the parameter table: fitted, per-filter and derived values.

    Parameters
    ----------
    mod : model object
        BAGLE model.
    data : dict, optional
        Data dictionary (filter names for the per-filter columns).

    Returns
    -------
    rows : list of tuple
        ``(section, name, values, unit)``; ``values`` is a list of formatted
        strings (one per filter for per-filter parameters).
    filters : list of str
        Column names of the per-filter parameters.
    """
    fitted = list(getattr(mod, 'fitter_param_names', []) or [])
    phot = list(getattr(mod, 'phot_param_names', []) or [])
    filt = set(getattr(mod, 'filt_param_names', []) or []) | set(phot)

    # Per-filter column names.
    n_filt = 1
    for pname in fitted + phot:
        if pname in filt and _param_value(mod, pname) is not None:
            n_filt = max(n_filt, np.size(_param_value(mod, pname)))
    filters = [f'filter {i + 1}' for i in range(n_filt)]
    if data is not None:
        n_phot = _count_data_sets(data, 't_phot')
        names = _filter_names(data, 'phot', n_phot)
        filters[:min(n_phot, n_filt)] = names[:n_filt]

    def fmt(value):
        # Compact number format for the table.
        value = float(value)
        if value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
            return f'{value:.4g}'
        return f'{value:.4f}'.rstrip('0').rstrip('.')

    rows, seen = [], set()
    for pname in fitted + [p for p in phot if p not in fitted]:
        value = _param_value(mod, pname)
        if value is None or pname in seen:
            continue
        seen.add(pname)
        section = 'per filter' if pname in filt else 'fitted'
        vals = [fmt(v) for v in np.atleast_1d(value).ravel()]
        rows.append((section, pname, vals, _param_unit(mod, pname)))

    # Derived quantities not already listed.
    for pname in _DERIVED_PARAMS:
        value = _param_value(mod, pname)
        if pname in seen or value is None or np.size(value) != 1:
            continue
        seen.add(pname)
        rows.append(('derived', pname, [fmt(np.ravel(value)[0])],
                     _param_unit(mod, pname)))

    return rows, filters


def _split_parameter_rows(rows):
    """
    Split parameter rows into global and per-filter tables.

    Parameters
    ----------
    rows : list of tuple
        Rows from :func:`event_parameter_rows`.

    Returns
    -------
    global_rows : list of tuple
        ``(section, name, value, unit)`` for fitted and derived scalars.
    filter_rows : list of tuple
        ``(name, values, unit)`` for per-filter parameters.
    """
    global_rows = [(sec, name, vals[0], unit) for sec, name, vals, unit in rows
                   if sec != 'per filter']
    filter_rows = [(name, vals, unit) for sec, name, vals, unit in rows
                   if sec == 'per filter']

    return global_rows, filter_rows


def plot_event_parameters(mod, data=None, title=None):
    """
    Compact parameter tables with units.

    A global table (fitted, then derived quantities, shaded) and a
    per-filter table with one column per filter; no repeated entries.

    Parameters
    ----------
    mod : model object
        BAGLE model.
    data : dict, optional
        Data dictionary (filter names for the per-filter columns).
    title : str, optional
        Title (default: model class name).

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    rows, filters = event_parameter_rows(mod, data)
    global_rows, filter_rows = _split_parameter_rows(rows)
    n_filt = max([len(v) for _n, v, _u in filter_rows], default=0)

    def style_table(table):
        # Light grid, bold header. The table fills its axes exactly
        # (bbox below); the figure height sets the row height.
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (r, _c), cell in table.get_celld().items():
            cell.set_edgecolor('0.85')
            if r == 0:
                cell.set_text_props(weight='bold')
        return None

    with plt.rc_context(_EVENT_STYLE):
        n_g, n_f = len(global_rows) + 1, (len(filter_rows) + 1 if filter_rows else 0)
        # 0.24 inch per table row, plus room for the title and the gap.
        height = 0.9 + 0.24 * (n_g + n_f)
        fig = plt.figure(figsize=(max(5.0, 2.6 + 1.2 * n_filt), height))
        gs = fig.add_gridspec(2 if filter_rows else 1, 1,
                              height_ratios=[n_g, n_f] if filter_rows else [1],
                              hspace=0.15)

        # Global parameters: fitted (white) then derived (grey).
        ax = fig.add_subplot(gs[0])
        ax.set_axis_off()
        colors = [['#FFFFFF' if sec == 'fitted' else '#F3F3F3'] * 3
                  for sec, _n, _v, _u in global_rows]
        table = ax.table(cellText=[[n, u, v] for _s, n, v, u in global_rows],
                         colLabels=['parameter', 'unit', 'value'],
                         cellColours=colors, bbox=[0.0, 0.0, 1.0, 1.0],
                         cellLoc='left', colLoc='left')
        style_table(table)
        ax.set_title(title or type(mod).__name__, pad=4)

        # Per-filter parameters: one value column per filter.
        if filter_rows:
            axf = fig.add_subplot(gs[1])
            axf.set_axis_off()
            cells = [[n, u] + v + [''] * (n_filt - len(v))
                     for n, v, u in filter_rows]
            table = axf.table(cellText=cells,
                              colLabels=['parameter', 'unit'] + filters[:n_filt],
                              bbox=[0.0, 0.0, 1.0, 1.0], cellLoc='left',
                              colLoc='left')
            style_table(table)

    return fig


def _fig_to_base64(fig):
    """
    PNG of a figure as a base64 string (for embedding in HTML).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure.

    Returns
    -------
    b64 : str
        Base64-encoded PNG.
    """
    import base64
    import io

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')

    return base64.b64encode(buf.getvalue()).decode('ascii')


def make_event_summary(mod, data, outfile, input_model=None, title=None,
                       notes=None):
    """
    One HTML summary page per event with all model-and-data figures.

    The page has a header, a table of chi^2 per data set, the parameter
    table (fitted, per filter, derived, with units), the combined light
    curve, and the on-sky and time-series astrometry of each astrometric
    data set. Figures are embedded as PNG, so the file stands alone.

    Parameters
    ----------
    mod : model object
        BAGLE model.
    data : dict
        BAGLE data dictionary (``target``, ``phot_data`` and ``ast_data``
        are used for labels when present).
    outfile : str
        Output HTML path.
    input_model : model object, optional
        Comparison model drawn dashed in every figure.
    title : str, optional
        Page title (default: ``data['target']`` and the model class).
    notes : str, optional
        Free text shown under the title (e.g. fit settings).

    Returns
    -------
    figs : dict
        Figure name to ``matplotlib.figure.Figure`` (closed in pyplot).
    """
    import html as html_lib

    n_phot = _count_data_sets(data, 't_phot')
    n_ast = _count_data_sets(data, 't_ast')
    phot_names = _filter_names(data, 'phot', n_phot)
    ast_names = _filter_names(data, 'ast', n_ast)
    figs = {}

    # Figures, closed in pyplot as soon as they are made.
    if getattr(mod, 'photometryFlag', False) and n_phot > 0:
        figs['photometry'] = plot_event_photometry(mod, data,
                                                   input_model=input_model)
        plt.close(figs['photometry'])
    if getattr(mod, 'astrometryFlag', False) and n_ast > 1:
        # Several astrometric data sets: all of them in one frame first.
        figs['astrometry_sky_joint'] = plot_event_astrometry_joint_sky(
            mod, data, input_model=input_model)
        plt.close(figs['astrometry_sky_joint'])
        figs['astrometry_time_joint'] = plot_event_astrometry_joint_time(
            mod, data, input_model=input_model)
        plt.close(figs['astrometry_time_joint'])
    if getattr(mod, 'astrometryFlag', False) and n_ast > 0:
        for j in range(n_ast):
            figs[f'astrometry_sky_{j + 1}'] = plot_event_astrometry_sky(
                mod, data, ast_idx=j, input_model=input_model)
            plt.close(figs[f'astrometry_sky_{j + 1}'])
            figs[f'astrometry_time_{j + 1}'] = plot_event_astrometry_time(
                mod, data, ast_idx=j, input_model=input_model)
            plt.close(figs[f'astrometry_time_{j + 1}'])

    # Goodness of fit per data set.
    chi_rows = []
    if getattr(mod, 'photometryFlag', False):
        for i in range(n_phot):
            n = str(i + 1)
            chi2 = np.nansum(mod.get_chi2_photometry(
                data['t_phot' + n], data['mag' + n], data['mag_err' + n], i))
            chi_rows.append((phot_names[i], 'photometry', data['t_phot' + n].size,
                             chi2))
    if getattr(mod, 'astrometryFlag', False):
        filt_idx = _ast_filter_indices(data, n_phot, n_ast)
        for j in range(n_ast):
            n = str(j + 1)
            kw = {}
            if data.get('scan_angle' + n) is not None:
                kw['scan_angle'] = data['scan_angle' + n]
            chi2 = np.nansum(mod.get_chi2_astrometry(
                data['t_ast' + n], data['xpos' + n], data.get('ypos' + n),
                data['xpos_err' + n], data.get('ypos_err' + n),
                filt_idx=filt_idx[j], **kw))
            n_pts = data['t_ast' + n].size * (1 if 'scan_angle' in kw else 2)
            chi_rows.append((ast_names[j], 'astrometry', n_pts, chi2))

    # Parameter tables as HTML: global (fitted, derived) and per filter.
    rows, filters = event_parameter_rows(mod, data)
    global_rows, filter_rows = _split_parameter_rows(rows)
    n_filt = max([len(v) for _n, v, _u in filter_rows], default=0)
    esc = html_lib.escape
    par_html = ['<table class="params"><tr><th>parameter</th><th>unit</th>'
                '<th>value</th></tr>']
    for section, name, value, unit in global_rows:
        par_html.append(f'<tr class="{section}"><td>{esc(name)}</td>'
                        f'<td>{esc(unit)}</td><td class="num">{esc(value)}</td></tr>')
    par_html.append('</table>')
    if filter_rows:
        par_html.append('<h3>Per filter</h3><table class="params"><tr>'
                        '<th>parameter</th><th>unit</th>'
                        + ''.join(f'<th>{esc(f)}</th>' for f in filters[:n_filt])
                        + '</tr>')
        for name, vals, unit in filter_rows:
            vals = vals + [''] * (n_filt - len(vals))
            par_html.append(f'<tr><td>{esc(name)}</td><td>{esc(unit)}</td>'
                            + ''.join(f'<td class="num">{esc(v)}</td>' for v in vals)
                            + '</tr>')
        par_html.append('</table>')

    chi_html = ['<table class="params"><tr><th>data set</th><th>kind</th>'
                '<th>N</th><th>χ²</th><th>χ²/N</th></tr>']
    for name, kind, n_pts, chi2 in chi_rows:
        chi_html.append(f'<tr><td>{esc(name)}</td><td>{kind}</td>'
                        f'<td class="num">{n_pts}</td>'
                        f'<td class="num">{chi2:.1f}</td>'
                        f'<td class="num">{chi2 / max(n_pts, 1):.2f}</td></tr>')
    chi_html.append('</table>')

    # Page.
    target = data.get('target', '')
    page_title = title or (f'{target} — {type(mod).__name__}' if target
                           else type(mod).__name__)
    imgs = []
    for name, fig in figs.items():
        caption = name.replace('_', ' ')
        imgs.append(f'<figure><img src="data:image/png;base64,'
                    f'{_fig_to_base64(fig)}" alt="{esc(caption)}">'
                    f'<figcaption>{esc(caption)}</figcaption></figure>')
    style = """
body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 24px;
       color: #222; max-width: 1200px; }
h1 { font-size: 22px; margin-bottom: 4px; }
h2 { font-size: 16px; margin-top: 28px; border-bottom: 1px solid #ddd; }
.notes { color: #555; }
.cols { display: flex; flex-wrap: wrap; gap: 32px; align-items: flex-start; }
table.params { border-collapse: collapse; font-size: 13px; }
table.params th, table.params td { padding: 3px 10px; border-bottom: 1px solid #eee;
       text-align: left; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
tr.derived { background: #F3F3F3; } h3 { font-size: 14px; margin: 16px 0 4px; }
figure { margin: 12px 0; } img { max-width: 100%; }
figcaption { font-size: 12px; color: #666; }
"""
    parts = [
        '<!DOCTYPE html><html><head><meta charset="utf-8">',
        f'<title>{esc(page_title)}</title><style>{style}</style></head><body>',
        f'<h1>{esc(page_title)}</h1>',
        f'<p class="notes">{esc(notes)}</p>' if notes else '',
        '<div class="cols"><div><h2>Fit quality</h2>', *chi_html,
        '</div><div><h2>Parameters</h2>', *par_html, '</div></div>',
        '<h2>Figures</h2>', *imgs, '</body></html>',
    ]
    with open(outfile, 'w') as f:
        f.write('\n'.join(parts))

    return figs
