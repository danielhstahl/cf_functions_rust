use num_complex::Complex;
use special::Gamma;
/// Returns log of CGMY characteristic function
///
/// # Remarks
///
/// See [cgmy](http://finance.martinsewell.com/stylized-facts/distribution/CarrGemanMadanYor2002.pdf) pg 10
///
/// The argument follows this library's convention of "ui" rather than "u", ie the
/// exponential is `e^{u x}` instead of `e^{i u x}`.
///
/// NOTE on the parameter order: in this implementation `m` is the exponential decay rate of the
/// *positive* jump tail and `g` the decay rate of the *negative* jump tail, which is the opposite of
/// the original CGMY notation (`G` for x>0, `M` for x<0). The two are used consistently throughout
/// the crate so nothing is numerically wrong, but do not pass literature-fitted (C,G,M,Y) directly.
///
/// # Examples
///
/// ```
/// extern crate num_complex;
/// use num_complex::Complex;
/// extern crate cf_functions;
/// # fn main() {
/// let u = Complex::new(1.0, 1.0);
/// let c = 0.5;
/// let g = 4.0;
/// let m = 3.0;
/// let y = 0.6;
/// let log_cf = cf_functions::cgmy::cgmy_log_cf(
///     &u, c, g, m, y
/// );
/// # }
/// ```
pub fn cgmy_log_cf(u: &Complex<f64>, c: f64, g: f64, m: f64, y: f64) -> Complex<f64> {
    if crate::utils::is_same(y, 1.0) {
        //removable singularity: Gamma(-y) has a pole at y=1 while the bracket vanishes there.
        //limit is c*[(m-u)ln(m-u) - m ln(m) + (g+u)ln(g+u) - g ln(g)]
        c * ((m - u) * (m - u).ln() - m * m.ln() + (g + u) * (g + u).ln() - g * g.ln())
    } else if crate::utils::is_same(y, 0.0) {
        //limit is the log cf of a difference of two gamma variables:
        //-c*[ln(1-u/m) + ln(1+u/g)]
        -c * ((1.0 - u / m).ln() + (1.0 + u / g).ln())
    } else {
        c * (-y).gamma() * ((m - u).powf(y) + (g + u).powf(y) - m.powf(y) - g.powf(y))
    }
}

/// Returns the log Laplace exponent, in `w`, of the magnitudes of the negative jumps of a CGMY
/// process whose negative tail decays at rate `rate` (the `g` argument of [cgmy_log_cf]).
///
/// A CGMY process with `y` in (0,1) splits into two independent subordinators; this is the one
/// driven by the negative jumps, expressed in the *magnitude* of the jump: with jump sizes
/// `-z, z>0`, the returned function is `int (e^{w z} - 1) mu(dz)` where
/// `mu(dz) = c z^{-1-y} e^{-rate z} dz`.
///
/// Only a subordinator (finite `int_0^1 z mu(dz)`) exists for `y < 1`; for `y >= 1` the returned
/// expression is the analytic continuation of the closed form and is not the Laplace exponent of
/// any increasing process.  At `y = 1` it has a pole and NaN is returned.
fn cgmy_log_cf_lower_side(u: &Complex<f64>, c: f64, rate: f64, y: f64) -> Complex<f64> {
    if crate::utils::is_same(y, 1.0) {
        //Unlike the full CGMY cf, the one sided exponent does *not* have a removable singularity at
        //y = 1: Gamma(-y) has a pole there while the bracket tends to -u, so the expression behaves
        //like -c*u/(y-1).  This is the same divergence as the one sided mean (see
        //cgmy_expectation_lower_side) and reflects the fact that the one sided process is not a
        //subordinator for y >= 1.
        return Complex::new(f64::NAN, f64::NAN);
    } else if crate::utils::is_same(y, 0.0) {
        //limit of c*Gamma(-y)*((rate-u)^y - rate^y) as y -> 0 is -c*ln(1-u/rate)
        -c * (1.0 - u / rate).ln()
    } else {
        c * (-y).gamma() * ((rate - u).powf(y) - rate.powf(y))
    }
}

/// Returns log of CGMY-diffusion characteristic function adjusted to be risk neutral
///
/// # Remarks
///
/// See [cgmy](http://finance.martinsewell.com/stylized-facts/distribution/CarrGemanMadanYor2002.pdf) pg 12 and 13
///
/// # Examples
///
/// ```
/// extern crate num_complex;
/// use num_complex::Complex;
/// extern crate cf_functions;
/// # fn main() {
/// let u = Complex::new(1.0, 1.0);
/// let c = 0.5;
/// let g = 4.0;
/// let m = 3.0;
/// let y = 0.6;
/// let rate = 0.05; //risk free rate
/// let sigma_1 = 0.3; //volatility of diffusion
/// let sigma_2= 1.0; //constant multiplying CGMY
/// let log_cf = cf_functions::cgmy::cgmy_log_risk_neutral_cf(
///     &u, c, g, m, y, rate, sigma_1, sigma_2
/// );
/// # }
/// ```
pub fn cgmy_log_risk_neutral_cf(
    u: &Complex<f64>,
    c: f64,
    g: f64,
    m: f64,
    y: f64,
    rate: f64,
    sigma_1: f64, //diffusion
    sigma_2: f64, //constant multiplying CGMY, typically 1.0
) -> Complex<f64> {
    let cmp_mu =
        rate - sigma_1.powi(2) * 0.5 - cgmy_log_cf(&Complex::new(sigma_2, 0.0), c, g, m, y);
    crate::gauss::gauss_log_cf_cmp(u, &cmp_mu, sigma_1) + cgmy_log_cf(&(u * sigma_2), c, g, m, y)
}

/// Returns log of time changed CGMY characteristic function with correlation between the diffusion of the time changed process and the underlying.
///
/// # Remarks
/// The time change is assumed to be a CIR process with long run mean of 1.0.
///
/// # Examples
///
/// ```
/// extern crate num_complex;
/// use num_complex::Complex;
/// extern crate cf_functions;
/// # fn main() {
/// let u = Complex::new(1.0, 1.0);
/// let c = 0.5;
/// let g = 4.0;
/// let m = 3.0;
/// let y = 0.6;
/// let sigma = 0.3; //volatility of underlying diffusion
/// let t = 0.5; //time horizon
/// let speed = 0.5; //speed of CIR process
/// let v0 = 0.9; //initial value of CIR process
/// let eta_v = 0.3; //volatility of CIR process
/// let rho = -0.5; //correlation between diffusions
/// let log_cf = cf_functions::cgmy::cgmy_time_change_log_cf(
///     &u, t, c, g, m, y,
///     sigma, v0, speed, eta_v, rho
/// );
/// # }
/// ```
pub fn cgmy_time_change_log_cf(
    u: &Complex<f64>,
    t: f64,
    c: f64,
    g: f64,
    m: f64,
    y: f64,
    sigma: f64,
    v0: f64,
    speed: f64,
    eta_v: f64,
    rho: f64,
) -> Complex<f64> {
    crate::affine_process::generic_leverage_diffusion(
        u,
        &|u| cgmy_log_risk_neutral_cf(u, c, g, m, y, 0.0, sigma, 1.0),
        t,
        sigma,
        v0,
        speed,
        eta_v,
        rho,
    )
}

/// Log CF of a leverage-neutral, self-exciting pure jump model.
///
/// `cf_negative` is the log Laplace exponent, in the *magnitude* `z>0` of a negative jump, of the
/// jumps shared by the log price and the variance rate `v`, ie
/// `cf_negative(w) = int (e^{w z}-1) mu(dz)`.
/// Each such jump moves the log price by `-sigma*z` and moves `v` *up* by `eta_v*z`, and they
/// arrive at rate `v*mu(dz)`, which is what makes the model self-exciting (leverage without
/// correlation).
/// `expected_value_jump` is the resulting contribution of those jumps to the drift of `v`, ie
/// `eta_v * int z mu(dz)`.
/// `cf` is the per unit of clock log CF of the log price, convexity adjusted so that `cf(1)=0`.
fn leverage_neutral_pure_jump_log_cf(
    u: &Complex<f64>,
    cf_negative: &impl Fn(&Complex<f64>) -> Complex<f64>, //
    cf: &impl Fn(&Complex<f64>) -> Complex<f64>,
    expected_value_jump: f64, //eta_v * int z mu(dz): the jump contribution to the drift of v
    speed: f64,               //"k"
    eta_v: f64,
    sigma: f64,
    v0: f64,
    t: f64,
    num_steps: usize,
) -> Complex<f64> {
    //dv = (speed - khat*v) ds + eta_v*z*N with z>0 arriving at rate v*mu(dz), so the affine drift of
    //v is c0 + c1*v with c0 = speed and c1 = eta_v*int z mu(dz) - khat.  The long run mean of v is
    //-c0/c1, so khat must be speed + expected_value_jump to keep the clock at expectation one.
    let khat = speed + expected_value_jump;
    crate::affine_process::leverage_neutral_generic(
        &u,
        &cf_negative,
        &cf,
        0.0,
        0.0,
        speed,
        -khat,
        v0,
        0.0,
        -sigma, //the shared jumps move the log price down, so u_sigma = -sigma*u
        0.0,
        0.0,
        eta_v,
        t,
        num_steps,
    )
}

/// Returns time changed (self-exciting) CGMY characteristic function, where the leverage effect is
/// delivered by jumps shared with the variance rate rather than by correlation.
///
/// # Remarks
/// The pure-jump time change is an affine mean-reverting variance rate with long run mean of 1.0.
/// For more information, see
/// https://poseidon01.ssrn.com/delivery.php?ID=737027111000006077113070089110095064016020050037028066000080065074127006086092092026061120060015055036110006010126103066122080108059078076004070004065091125021108014077028121011029092117112080127092065007111098070065099086069122086067104098093017117&EXT=pdf&INDEX=TRUE
/// page 11.
///
/// The shared jumps are the *negative* jumps of the CGMY process, ie the side whose magnitudes
/// decay at rate `g`: a jump of magnitude `z` moves the log price by `-sigma*z` and moves the
/// variance rate *up* by `eta_v*z`, and such jumps arrive at rate `v_t*mu(dz)`.  Volatility
/// therefore spikes on market sell-offs (negative leverage).  The positive side, controlled by
/// `m`, is independent of the variance rate.
///
/// Since the shared side must be a subordinator (`int_0^1 z mu(dz) < infinity`), the model is only
/// well defined for `y < 1`.  For `y >= 1` the expression below is an analytic continuation of the
/// closed form rather than the transform of a self-exciting process.
///
/// # Examples
///
/// ```
/// extern crate num_complex;
/// use num_complex::Complex;
/// extern crate cf_functions;
/// # fn main() {
/// let u = Complex::new(1.0, 1.0);
/// let c = 0.5;
/// let g = 4.0;
/// let m = 3.0;
/// let y = 0.6;
/// let sigma = 0.3; //volatility of underlying asset
/// let t = 0.5; //time horizon
/// let rate = 0.05;
/// let speed = 0.5; //speed of mean reversion of the variance rate
/// let v0 = 0.9; //initial value of the variance rate
/// let eta_v = 0.3; //jump in the variance rate, relative to the jump size in the log price
/// let cf = cf_functions::cgmy::cgmyse_time_change_cf(
///     t, rate, c, g, m, y,
///     sigma, v0, speed, eta_v, 128
/// );
/// let value_of_cf=cf(&Complex::new(0.05, -0.5));
/// # }
/// ```
pub fn cgmyse_time_change_cf(
    t: f64,
    rate: f64,
    c: f64,
    g: f64,
    m: f64,
    y: f64,
    sigma: f64,
    v0: f64,
    speed: f64,
    eta_v: f64,
    num_steps: usize,
) -> impl Fn(&Complex<f64>) -> Complex<f64> {
    let expected_value_jump = cgmy_expectation_lower_side(c, g, y) * eta_v;
    move |u: &Complex<f64>| {
        (leverage_neutral_pure_jump_log_cf(
            &u,
            &|u| cgmy_log_cf_lower_side(&u, c, g, y),
            &|u| cgmy_log_risk_neutral_cf(&u, c, g, m, y, 0.0, 0.0, sigma),
            expected_value_jump,
            speed,
            eta_v,
            sigma,
            v0,
            t,
            num_steps,
        ) + rate * u * t)
            .exp()
    }
}

/// Returns log of time changed CGMY characteristic function with correlation between the
/// diffusion of the time changed process and the underlying.
///
/// # Remarks
/// The time change is assumed to be a CIR process with long run mean of 1.0.
///
/// # Examples
///
/// ```
/// extern crate num_complex;
/// use num_complex::Complex;
/// extern crate cf_functions;
/// # fn main() {
/// let u = Complex::new(1.0, 1.0);
/// let c = 0.5;
/// let g = 4.0;
/// let m = 3.0;
/// let y = 0.6;
/// let sigma = 0.3; //volatility of underlying diffusion
/// let t = 0.5; //time horizon
/// let rate = 0.05;
/// let speed = 0.5; //speed of CIR process
/// let v0 = 0.9; //initial value of CIR process
/// let eta_v = 0.3; //volatility of CIR process
/// let rho = -0.5; //correlation between diffusions
/// let cf = cf_functions::cgmy::cgmy_time_change_cf(
///     t, rate, c, g, m, y,
///     sigma, v0, speed, eta_v, rho
/// );
/// let value_of_cf=cf(&Complex::new(0.05, -0.5));
/// # }
/// ```
pub fn cgmy_time_change_cf(
    t: f64,
    rate: f64,
    c: f64,
    g: f64,
    m: f64,
    y: f64,
    sigma: f64,
    v0: f64,
    speed: f64,
    eta_v: f64,
    rho: f64,
) -> impl Fn(&Complex<f64>) -> Complex<f64> {
    move |u| {
        (rate * t * u + cgmy_time_change_log_cf(u, t, c, g, m, y, sigma, v0, speed, eta_v, rho))
            .exp()
    }
}

//http://www.math.chalmers.se/~palbin/YongqiangBu.pdf page 15
pub fn cgmy_expectation(c: f64, g: f64, m: f64, y: f64) -> f64 {
    if crate::utils::is_same(y, 1.0) {
        //removable singularity: limit of c*Gamma(1-y)*(m^(y-1) - g^(y-1)) as y -> 1 is c*ln(g/m)
        c * (g / m).ln()
    } else if crate::utils::is_same(y, 0.0) {
        c * (1.0 / m - 1.0 / g)
    } else {
        c * (1.0 - y).gamma() * (m.powf(y - 1.0) - g.powf(y - 1.0))
    }
}
/// Returns the expectation of the magnitudes of the negative jumps of a CGMY process, ie the
/// jumps whose magnitudes decay at rate `rate`, per unit of time and per unit of intensity.
///
/// This is `c*Gamma(1-y)*rate^(y-1)`, which is finite and positive only for `y < 1`; the one sided
/// process is not a subordinator for `y >= 1` and the mean diverges at `y = 1`.
pub fn cgmy_expectation_lower_side(c: f64, rate: f64, y: f64) -> f64 {
    if crate::utils::is_same(y, 1.0) {
        f64::INFINITY
    } else if crate::utils::is_same(y, 0.0) {
        c / rate
    } else {
        c * (1.0 - y).gamma() * rate.powf(y - 1.0)
    }
}

/// Returns volatility of CGMY, as the square root of the second moment of the process over
/// `maturity` (not the standard deviation, which would subtract the square of the mean).  It is
/// only used to pick integration bounds, eg for Fang-Oost pricing.
pub fn cgmy_diffusion_vol(sigma: f64, c: f64, g: f64, m: f64, y: f64, maturity: f64) -> f64 {
    ((sigma.powi(2) + c * (2.0 - y).gamma() * (m.powf(y - 2.0) + g.powf(y - 2.0))) * maturity)
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::*;
    use rayon::prelude::*;
    fn test_exp_cf(u: &Complex<f64>, lambda: f64) -> Complex<f64> {
        lambda / (lambda - u)
    }
    #[test]
    fn cgmy_expectation_test() {
        let num_steps = 1024;
        let x_min = -10.0;
        let x_max = 10.0;
        let c = 0.5;
        let m = 2.0;
        let g = 3.0; //g is larger than m, so distribution is right skewed; expectation is positive
        let y = 1.2;
        let cf = |u: &Complex<f64>| cgmy_log_cf(&u, c, g, m, y).exp();
        let discrete_cf = fang_oost::get_discrete_cf(num_steps, x_min, x_max, &cf);
        let approx_expectation = //0.2824205454935122
            cf_dist_utils::get_expectation_discrete_cf(x_min, x_max, &discrete_cf);
        let expectation = cgmy_expectation(c, g, m, y); //
        assert_abs_diff_eq!(expectation, approx_expectation, epsilon = 0.00001);
    }
    #[test]
    fn cgmy_expectation_test_y_less_than_1() {
        let num_steps = 1024;
        let x_min = -10.0;
        let x_max = 10.0;
        let c = 0.5;
        let m = 2.0;
        let g = 3.0; //g is larger than m, so distribution is right skewed; expectation is positive
        let y = 0.5;
        let cf = |u: &Complex<f64>| cgmy_log_cf(&u, c, g, m, y).exp();
        let discrete_cf = fang_oost::get_discrete_cf(num_steps, x_min, x_max, &cf);
        let approx_expectation = //0.2824205454935122
            cf_dist_utils::get_expectation_discrete_cf(x_min, x_max, &discrete_cf);
        let expectation = cgmy_expectation(c, g, m, y); //
        assert_abs_diff_eq!(expectation, approx_expectation, epsilon = 0.00001);
    }
    #[test]
    fn cgmy_partial_expectation_test() {
        let num_steps = 1024;
        let x_min = -10.0;
        let x_max = 10.0;
        let c = 0.5;
        let m = 2.0;
        let y = 1.2;
        let cf = |u: &Complex<f64>| cgmy_log_cf_lower_side(&u, c, m, y).exp();
        let discrete_cf = fang_oost::get_discrete_cf(num_steps, x_min, x_max, &cf);

        let approx_expectation =
            cf_dist_utils::get_expectation_discrete_cf(x_min, x_max, &discrete_cf);

        let expectation = cgmy_expectation_lower_side(c, m, y);
        assert_abs_diff_eq!(expectation, approx_expectation, epsilon = 0.00001);
    }
    #[test]
    fn cgmy_partial_expectation_test_y_less_than_1() {
        let num_steps = 1024;
        let x_min = -10.0;
        let x_max = 10.0;
        let c = 0.5;
        let m = 2.0;

        let y = 0.5;
        let cf = |u: &Complex<f64>| cgmy_log_cf_lower_side(&u, c, m, y).exp();
        let discrete_cf = fang_oost::get_discrete_cf(num_steps, x_min, x_max, &cf);

        let approx_expectation =
            cf_dist_utils::get_expectation_discrete_cf(x_min, x_max, &discrete_cf);

        let expectation = cgmy_expectation_lower_side(c, m, y);
        assert_abs_diff_eq!(expectation, approx_expectation, epsilon = 0.00001);
    }
    //these tests are to demonstrate, on an easy distribution,
    //how the correct expectation can be obtained even when
    //using domains over which the distribution is not
    //defined
    #[test]
    fn test_exp_normal() {
        let lambda = 2.0;
        let num_steps = 1024;
        let x_min = -20.0;
        let x_max = 20.0;
        let cf = |u: &Complex<f64>| test_exp_cf(&u, lambda);
        let discrete_cf = fang_oost::get_discrete_cf(num_steps, x_min, x_max, &cf);
        let approx_expectation =
            cf_dist_utils::get_expectation_discrete_cf(x_min, x_max, &discrete_cf);
        assert_abs_diff_eq!(0.5, approx_expectation, epsilon = 0.00001);
    }
    //these tests are to demonstrate, on an easy distribution,
    //how the correct expectation can be obtained even when
    //using domains over which the distribution is not
    //defined
    #[test]
    fn test_exp_negative() {
        let lambda = 2.0;
        let num_steps = 1024;
        let x_min = -20.0;
        let x_max = 20.0;
        let cf = |u: &Complex<f64>| test_exp_cf(&(-u), lambda);
        let discrete_cf = fang_oost::get_discrete_cf(num_steps, x_min, x_max, &cf);
        let approx_expectation =
            cf_dist_utils::get_expectation_discrete_cf(x_min, x_max, &discrete_cf);
        assert_abs_diff_eq!(-0.5, approx_expectation, epsilon = 0.00001);
    }
    #[test]
    fn cgmyse_option_price_test_special_case() {
        let sigma = 1.0; //to be able to compare apples to apples
        let c = 1.0;
        let g = 5.0;
        let m = 5.0;
        let y = 1.5;
        let speed = 0.0;
        let v0 = 1.0;
        let eta_v = 0.0;
        let strikes = vec![100.0];
        let num_u: usize = 256;
        let num_steps: usize = 256;
        let t = 1.0;
        let rate = 0.1;
        let asset = 100.0;
        let vol = cgmy_diffusion_vol(0.0, c, g, m, y, t);
        let max_strike = (10.0 * vol).exp() * asset;
        let cf_inst_se =
            cgmyse_time_change_cf(t, rate, c, g, m, y, sigma, v0, speed, eta_v, num_steps);
        let cf_inst = cgmy_time_change_cf(t, rate, c, g, m, y, 0.0, v0, 0.0, 0.0, 0.0);
        let results_se = fang_oost_option::option_pricing::fang_oost_call_price(
            num_u,
            asset,
            &strikes,
            max_strike,
            rate,
            t,
            &cf_inst_se,
        );
        let results = fang_oost_option::option_pricing::fang_oost_call_price(
            num_u, asset, &strikes, max_strike, rate, t, &cf_inst,
        );
        assert_abs_diff_eq!(results_se[0], results[0], epsilon = 0.00001);
    }
    #[test]
    fn cgmyse_option_price_test_special_case_y_less_than_1() {
        let sigma = 1.0; //to be able to compare apples to apples
        let c = 1.0;
        let g = 5.0;
        let m = 5.0;
        let y = 0.5;
        let speed = 0.0;
        let v0 = 1.0;
        let eta_v = 0.0;
        let strikes = vec![100.0];
        let num_u: usize = 256;
        let num_steps: usize = 256;
        let t = 1.0;
        let rate = 0.1;
        let asset = 100.0;
        let vol = cgmy_diffusion_vol(0.0, c, g, m, y, t);
        let max_strike = (10.0 * vol).exp() * asset;
        let cf_inst_se =
            cgmyse_time_change_cf(t, rate, c, g, m, y, sigma, v0, speed, eta_v, num_steps);
        let cf_inst = cgmy_time_change_cf(t, rate, c, g, m, y, 0.0, v0, 0.0, 0.0, 0.0);
        let results_se = fang_oost_option::option_pricing::fang_oost_call_price(
            num_u,
            asset,
            &strikes,
            max_strike,
            rate,
            t,
            &cf_inst_se,
        );
        let results = fang_oost_option::option_pricing::fang_oost_call_price(
            num_u, asset, &strikes, max_strike, rate, t, &cf_inst,
        );
        assert_abs_diff_eq!(results_se[0], results[0], epsilon = 0.00001);
    }
    #[test]
    fn cgmyse_option_price_test() {
        let sigma = 1.0; //to be able to compare apples to apples
        let c = 1.0;
        let g = 5.0;
        let m = 5.0;
        let y = 1.5;
        let speed = 0.3;
        let v0 = 1.0;
        let eta_v = 0.1;
        let strikes = vec![100.0];
        let num_u: usize = 256;
        let num_steps: usize = 256;
        let t = 1.0;
        let rate = 0.1;
        let asset = 100.0;
        let vol = cgmy_diffusion_vol(0.0, c, g, m, y, t);
        let max_strike = (10.0 * vol).exp() * asset;
        let cf_inst_se =
            cgmyse_time_change_cf(t, rate, c, g, m, y, sigma, v0, speed, eta_v, num_steps);
        let cf_inst = cgmy_time_change_cf(t, rate, c, g, m, y, 0.0, v0, 0.0, 0.0, 0.0);
        let results_se = fang_oost_option::option_pricing::fang_oost_call_price(
            num_u,
            asset,
            &strikes,
            max_strike,
            rate,
            t,
            &cf_inst_se,
        );
        let results = fang_oost_option::option_pricing::fang_oost_call_price(
            num_u, asset, &strikes, max_strike, rate, t, &cf_inst,
        );
        //negative correlation leads to lower call prices
        assert_eq!(results_se[0] < results[0], true);
    }
    #[test]
    fn cgmyse_option_price_expectation() {
        let sigma = 0.5;
        let c = 0.3;
        let g = 5.0;
        let m = 5.0;
        let y = 1.5;
        let speed = 0.3;
        let v0 = 1.0;
        let eta_v = 0.1;
        let num_u: usize = 256;
        let num_steps: usize = 256;
        let t = 1.2;
        let rate = 0.1;
        let max_x = 5.0;
        let min_x = -5.0;
        let cf_inst_se =
            cgmyse_time_change_cf(t, rate, c, g, m, y, sigma, v0, speed, eta_v, num_steps);
        let num_x = 1024;
        let dx = (max_x - min_x) / (num_x as f64 - 1.0);
        let expected_value = cf_dist_utils::get_pdf(num_x, num_u, min_x, max_x, &cf_inst_se)
            .map(|fang_oost::GraphElement { x, value }| value * x.exp() * dx)
            .sum();
        assert_abs_diff_eq!(expected_value, (rate * t).exp(), epsilon = 0.00001);
    }
    #[test]
    fn cgmyse_option_price_expectation_v0_not_1() {
        let sigma = 0.5;
        let c = 0.3;
        let g = 5.0;
        let m = 5.0;
        let y = 1.5;
        let speed = 0.3;
        let v0 = 0.9;
        let eta_v = 0.1;
        let num_u: usize = 256;
        let num_steps: usize = 256;
        let t = 1.2;
        let rate = 0.1;
        let max_x = 5.0;
        let min_x = -5.0;
        let cf_inst_se =
            cgmyse_time_change_cf(t, rate, c, g, m, y, sigma, v0, speed, eta_v, num_steps);
        let num_x = 1024;
        let dx = (max_x - min_x) / (num_x as f64 - 1.0);
        let expected_value = cf_dist_utils::get_pdf(num_x, num_u, min_x, max_x, &cf_inst_se)
            .map(|fang_oost::GraphElement { x, value }| value * x.exp() * dx)
            .sum();
        assert_abs_diff_eq!(expected_value, (rate * t).exp(), epsilon = 0.00001);
    }
    #[test]
    fn cgmyse_option_price_expectation_v0_not_1_y_less_than_1() {
        let sigma = 0.5;
        let c = 0.3;
        let g = 5.0;
        let m = 3.0;
        let y = 0.5;
        let speed = 0.3;
        let v0 = 0.9;
        let eta_v = 0.1;
        let num_u: usize = 1024;
        let num_steps: usize = 1024;
        let t = 1.2;
        let rate = 0.1;
        let max_x = 5.0;
        let min_x = -5.0;
        let cf_inst_se =
            cgmyse_time_change_cf(t, rate, c, g, m, y, sigma, v0, speed, eta_v, num_steps);
        let num_x = 1024;
        let dx = (max_x - min_x) / (num_x as f64 - 1.0);
        let expected_value = cf_dist_utils::get_pdf(num_x, num_u, min_x, max_x, &cf_inst_se)
            .map(|fang_oost::GraphElement { x, value }| value * x.exp() * dx)
            .sum();
        assert_abs_diff_eq!(expected_value, (rate * t).exp(), epsilon = 0.00001);
    }
    #[test]
    fn cgmy_option_price_expectation() {
        let sigma = 0.2;
        let c = 0.3;
        let g = 5.0;
        let m = 5.0;
        let y = 1.5;
        let speed = 0.3;
        let v0 = 1.0;
        let eta_v = 0.1;
        let num_u: usize = 256;
        let t = 1.2;
        let rate = 0.1;
        let max_x = 5.0;
        let min_x = -5.0;
        let cf_inst = cgmy_time_change_cf(t, rate, c, g, m, y, sigma, v0, speed, eta_v, -0.3);
        let num_x = 1024;
        let dx = (max_x - min_x) / (num_x as f64 - 1.0);
        let expected_value = cf_dist_utils::get_pdf(num_x, num_u, min_x, max_x, &cf_inst)
            .map(|fang_oost::GraphElement { x, value }| value * x.exp() * dx)
            .sum();
        assert_abs_diff_eq!(expected_value, (rate * t).exp(), epsilon = 0.00001);
    }
    #[test]
    fn cgmy_option_price_expectation_v0_not_1() {
        let sigma = 0.2;
        let c = 0.3;
        let g = 5.0;
        let m = 5.0;
        let y = 1.5;
        let speed = 0.3;
        let v0 = 0.9;
        let eta_v = 0.1;
        let num_u: usize = 256;
        let t = 1.2;
        let rate = 0.1;
        let max_x = 5.0;
        let min_x = -5.0;
        let cf_inst = cgmy_time_change_cf(t, rate, c, g, m, y, sigma, v0, speed, eta_v, -0.3);
        let num_x = 1024;
        let dx = (max_x - min_x) / (num_x as f64 - 1.0);
        let expected_value = cf_dist_utils::get_pdf(num_x, num_u, min_x, max_x, &cf_inst)
            .map(|fang_oost::GraphElement { x, value }| value * x.exp() * dx)
            .sum();
        assert_abs_diff_eq!(expected_value, (rate * t).exp(), epsilon = 0.00001);
    }
    #[test]
    fn cgmy_option_price_test() {
        //https://mpra.ub.uni-muenchen.de/8914/4/MPRA_paper_8914.pdf pg 18
        //S0 = 100, K = 100, r = 0.1, q = 0, C = 1, G = 5, M = 5, T = 1, Y=1.98
        let sigma = 0.0;
        let c = 1.0;
        let g = 5.0;
        let m = 5.0;
        let y = 1.5;
        let speed = 0.0;
        let v0 = 1.0;
        let eta_v = 0.0;
        let rho = 0.0;
        let strikes = vec![100.0];
        let num_u: usize = 256;
        let t = 1.0;
        let rate = 0.1;
        let asset = 100.0;
        let vol = cgmy_diffusion_vol(sigma, c, g, m, y, t);
        let max_strike = (10.0 * vol).exp() * asset;
        let cf_inst = cgmy_time_change_cf(t, rate, c, g, m, y, sigma, v0, speed, eta_v, rho);
        let results = fang_oost_option::option_pricing::fang_oost_call_price(
            num_u, asset, &strikes, max_strike, rate, t, &cf_inst,
        );
        assert_abs_diff_eq!(results[0], 49.790905469, epsilon = 0.00001);
    }

    //The special y = 0 and y = 1 branches must reproduce the limits of the general expression.
    //At y = 0 the CGMY process is a difference of two gammas: -c*[ln(1-u/m) + ln(1+u/g)].
    //At y = 1 the singularity of Gamma(-y) is cancelled by the bracket.
    #[test]
    fn cgmy_log_cf_special_y_values() {
        let u = Complex::new(0.3f64, 0.4f64);
        let (c, g, m) = (0.5, 4.0, 3.0);
        let at_zero = cgmy_log_cf(&u, c, g, m, 0.0);
        let near_zero = cgmy_log_cf(&u, c, g, m, 1e-7);
        assert_abs_diff_eq!(at_zero.re, near_zero.re, epsilon = 1e-6);
        assert_abs_diff_eq!(at_zero.im, near_zero.im, epsilon = 1e-6);
        let expected = -c * ((1.0 - u / m).ln() + (1.0 + u / g).ln());
        assert_abs_diff_eq!(at_zero.re, expected.re, epsilon = 1e-12);
        assert_abs_diff_eq!(at_zero.im, expected.im, epsilon = 1e-12);

        let at_one = cgmy_log_cf(&u, c, g, m, 1.0);
        let near_one = cgmy_log_cf(&u, c, g, m, 1.0 + 1e-7);
        assert_abs_diff_eq!(at_one.re, near_one.re, epsilon = 1e-6);
        assert_abs_diff_eq!(at_one.im, near_one.im, epsilon = 1e-6);
        //the cf must not degenerate to the constant function one
        assert!(at_one.re.abs() > 1e-4 || at_one.im.abs() > 1e-4);
        //cf(0) must still be one
        assert_abs_diff_eq!(
            cgmy_log_cf(&Complex::new(0.0, 0.0), c, g, m, 1.0).re,
            0.0,
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(
            cgmy_log_cf(&Complex::new(0.0, 0.0), c, g, m, 0.0).re,
            0.0,
            epsilon = 1e-12
        );
    }
    #[test]
    fn cgmy_log_cf_lower_side_special_y_values() {
        let u = Complex::new(0.3f64, 0.4f64);
        let (c, rate) = (0.5, 3.0);
        let expected = -c * (1.0 - u / rate).ln();
        let at_zero = cgmy_log_cf_lower_side(&u, c, rate, 0.0);
        assert_abs_diff_eq!(at_zero.re, expected.re, epsilon = 1e-12);
        assert_abs_diff_eq!(at_zero.im, expected.im, epsilon = 1e-12);
        assert_abs_diff_eq!(
            cgmy_log_cf_lower_side(&u, c, rate, 0.0).re,
            cgmy_log_cf_lower_side(&u, c, rate, 1e-7).re,
            epsilon = 1e-6
        );
        //the one sided exponent diverges at y = 1 (a pole, not a removable singularity)
        assert!(cgmy_log_cf_lower_side(&u, c, rate, 1.0).is_nan());
        assert!(cgmy_log_cf_lower_side(&u, c, rate, 1.0 + 1e-3).re < -1e2);
    }
    #[test]
    fn cgmy_expectation_special_y_values() {
        let (c, g, m) = (0.5, 4.0, 3.0);
        //y -> 0 gives c*(1/m - 1/g), y -> 1 gives c*ln(g/m)
        assert_abs_diff_eq!(
            cgmy_expectation(c, g, m, 0.0),
            c * (1.0 / m - 1.0 / g),
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(
            cgmy_expectation(c, g, m, 1.0),
            c * (g / m).ln(),
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(
            cgmy_expectation(c, g, m, 1.0),
            cgmy_expectation(c, g, m, 1.0 + 1e-7),
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(
            cgmy_expectation_lower_side(c, m, 0.0),
            c / m,
            epsilon = 1e-12
        );
        assert!(cgmy_expectation_lower_side(c, m, 1.0).is_infinite());
    }
    //The clock of a leverage neutral model must have expectation one, otherwise the time change is
    //mis-scaled.  The mean log return of the model is rate*t + (mean log return per unit of clock)
    //times E[int_0^t v_s ds], and the per unit of clock mean is sigma*psi'(0) - psi(sigma).
    #[test]
    fn cgmyse_clock_has_expectation_one() {
        let (c, g, m, sigma, t, rate, v0, num_steps) = (1.0, 5.0, 5.0, 0.5, 1.0, 0.05, 1.0, 1024);
        for y in &[0.3, 0.6, 0.9] {
            for speed in &[0.0, 0.3, 1.5] {
                for eta_v in &[0.0, 0.05, 0.4] {
                    let cf = cgmyse_time_change_cf(
                        t, rate, c, g, m, *y, sigma, v0, *speed, *eta_v, num_steps,
                    );
                    let h = 1e-4;
                    let slope = (cf(&Complex::new(h, 0.0)).ln() - cf(&Complex::new(-h, 0.0)).ln())
                        / (2.0 * h);
                    let per_clock = sigma * cgmy_expectation(c, g, m, *y)
                        - cgmy_log_cf(&Complex::new(sigma, 0.0), c, g, m, *y).re;
                    assert_abs_diff_eq!(slope.re, rate * t + per_clock * t, epsilon = 1e-6);
                }
            }
        }
    }
    #[test]
    fn cgmyse_is_a_martingale() {
        let (c, g, m, sigma, t, rate, num_steps) = (1.0, 5.0, 5.0, 0.5, 1.0, 0.05, 1024);
        for y in &[0.3, 0.6, 0.9] {
            for speed in &[0.0, 0.3, 1.5] {
                for eta_v in &[0.0, 0.05, 0.4] {
                    let cf = cgmyse_time_change_cf(
                        t, rate, c, g, m, *y, sigma, 0.9, *speed, *eta_v, num_steps,
                    );
                    let value = cf(&Complex::new(1.0, 0.0));
                    assert_abs_diff_eq!(value.re, (rate * t).exp(), epsilon = 1e-8);
                    assert_abs_diff_eq!(value.im, 0.0, epsilon = 1e-8);
                }
            }
        }
    }
    //Leverage delivered by shared jumps must make returns left skewed: a sell-off jump moves the
    //log price down and the variance rate up.  With g == m the uncoupled model is symmetric.
    #[test]
    fn cgmyse_leverage_makes_skew_negative() {
        let (c, g, m, y, sigma, t) = (1.0, 5.0, 5.0, 0.6, 0.5, 1.0);
        let skew = |speed: f64, eta_v: f64| -> f64 {
            let cf = cgmyse_time_change_cf(t, 0.0, c, g, m, y, sigma, 1.0, speed, eta_v, 1024);
            let h = 0.05;
            let l = |u: f64| cf(&Complex::new(u, 0.0)).ln().re;
            let k2 = (l(h) - 2.0 * l(0.0) + l(-h)) / (h * h);
            let k3 = (l(2.0 * h) - 2.0 * l(h) + 2.0 * l(-h) - l(-2.0 * h)) / (2.0 * h.powi(3));
            k3 / k2.powf(1.5)
        };
        assert_abs_diff_eq!(skew(0.0, 0.0), 0.0, epsilon = 1e-4);
        assert!(skew(0.3, 0.1) < -1e-4);
        assert!(skew(1.0, 0.5) < skew(0.3, 0.1));
    }
    //With no stochastic clock (speed = eta_v = 0) the variance rate is the constant v0, so the
    //time changed CF is the plain risk neutral CF with the exponent scaled by v0.
    #[test]
    fn cgmy_time_change_deterministic_clock_scales_with_v0() {
        let (c, g, m, y, sigma, t, rate) = (1.0, 5.0, 5.0, 1.5, 0.3, 1.0, 0.05);
        for v0 in &[0.5, 0.9, 1.0, 1.5] {
            let cf = cgmy_time_change_cf(t, rate, c, g, m, y, sigma, *v0, 0.0, 0.0, 0.0);
            let u = Complex::new(0.2, 0.3);
            let per_clock = cgmy_log_risk_neutral_cf(&u, c, g, m, y, 0.0, sigma, 1.0);
            let expected = (per_clock * *v0 * t + rate * u * t).exp();
            let value = cf(&u);
            assert_abs_diff_eq!(value.re, expected.re, epsilon = 1e-10);
            assert_abs_diff_eq!(value.im, expected.im, epsilon = 1e-10);
        }
    }
}
