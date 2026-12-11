// Native C++17 + pybind11 Tiangong 3 parallel ankle solver (aarch64 / x86_64).
// Drop-in ABI-compatible `sptlib_python.funcSPTrans` for NVIDIA Jetson AGX Thor,
// Jetson AGX Orin (32GB / 64GB), and standard x86_64 hosts.
//
// Zero external math deps (no Eigen/BLAS required); matches Tiangong 3
// `func_sp_trans_evt_opt.py` & vendor `sptlib_python` to <= 1e-6 rad.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace py = pybind11;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kAlphaOffset = 0.3401;
constexpr double kPitchOffset = 0.10663;

// Mechanical parameters (mm) matching Tiangong 3 parallel ankle linkage
constexpr double kBC = 35.0;
constexpr double kOA1 = 290.0;
constexpr double kOA2 = 220.0;
constexpr double kC1P1 = 290.0;
constexpr double kC2P2 = 220.0;
constexpr double kAB = 59.6325 * 0.5;

constexpr std::array<double, 3> kOP1Left = {-31.57, -59.6325 * 0.5, 15.12};
constexpr std::array<double, 3> kOP2Left = {-31.57,  59.6325 * 0.5, 15.12};
constexpr std::array<double, 3> kOP1Right = {-31.57,  59.6325 * 0.5, 15.12};
constexpr std::array<double, 3> kOP2Right = {-31.57, -59.6325 * 0.5, 15.12};

// Forward-kinematics 2->25->2 tanh MLP weights (from func_sp_trans_evt.cpp)
constexpr std::array<double, 50> kBa = {
    5.01180887, -4.77338457, -0.504475653, 4.8125906, 3.67095757,
    3.40015793, 1.56062818, 4.37187767, 2.07229614, 2.35218143,
    -3.14662838, 0.577116787, -1.85316408, -3.50117731, -2.91499901,
    -0.0838731378, -3.74497771, -1.41008174, -4.46540356, 0.263053358,
    2.36004949, 2.59871912, 1.45562673, -1.23755157, 3.58616161,
    3.0068655, 4.79975367, 7.41307545, -3.29685163, 0.01377228,
    0.671852052, -2.13718057, 1.57681942, -1.35346198, -2.9485414,
    -1.03279102, -1.64508784, -0.702655375, 2.55914021, 1.98113096,
    3.24453688, 2.65830588, -0.754839063, 2.00544262, 0.327798545,
    -5.2705965, 3.33826041, -5.52258301, -4.67725658, 2.5815866
};

constexpr std::array<double, 50> kCa = {
    -0.373872846, 0.574538827, 0.240405217, 0.153278992, 1.4712199,
    0.175985843, -0.234819874, -0.110083297, -0.426804364, -0.236210048,
    0.551380873, 0.354661345, 1.4466207, 0.293617785, 0.0384604149,
    0.0280831903, -0.576988876, -0.257872105, 0.173750192, 0.0049797222,
    -0.0825653598, -0.0519145578, 0.718010962, -0.018453354, -0.238188073,
    -0.124720804, 0.742604852, -0.0279851519, -3.0365448, 0.110259883,
    -0.0210730024, -0.00100412406, 1.67315853, -0.0453604907, -0.25124073,
    -0.0574171171, -0.56659323, 0.0522812456, -0.960258722, 2.63108826,
    0.0226245485, 0.0119267469, 0.470586956, 2.53956962, -0.0316371,
    0.0592211671, 7.87663651, 1.8574127, 3.51660967, -1.43897843
};

constexpr std::array<double, 25> kFv = {
    -7.79650164, 6.87141609, 7.87034941, -4.31690359, -3.189955,
    -3.06459093, -1.46385634, -2.70960784, -1.33105731, -0.548591495,
    1.2769326, 0.547474682, 0.251516759, -1.13887167, -1.35019851,
    0.550450623, -1.95644581, -0.618289113, -3.02663732, 0.640091181,
    3.33181071, 6.81882238, 5.14040184, -6.99544287, 7.07264233
};

constexpr std::array<double, 2> kFv1 = {1.83302295, -0.0763300955};
constexpr double kDenom0 = 2.86478901;
constexpr double kDenom1 = 2.86478901 - 1.71887338;
constexpr double kFinalOff0 = -0.34906584;
constexpr double kFinalOff1 = (-0.959931076) - 0.34906584;

inline bool all_finite4(const double* a) {
    return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]) && std::isfinite(a[3]);
}

inline void read_vec4(const py::array_t<double, py::array::c_style | py::array::forcecast>& arr,
                      double out[4]) {
    if (arr.size() != 4) {
        throw std::invalid_argument("Expected array of length 4");
    }
    const double* p = arr.data();
    for (int i = 0; i < 4; ++i) out[i] = p[i];
}

inline py::array_t<double> make_vec4(const double v[4]) {
    py::array_t<double> arr(4);
    double* dst = arr.mutable_data();
    for (int i = 0; i < 4; ++i) dst[i] = v[i];
    return arr;
}

inline bool solve2x2(const double M[2][2], const double b[2], double x[2]) {
    const double det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
    if (std::abs(det) > 1e-12) {
        const double inv_det = 1.0 / det;
        x[0] = ( M[1][1] * b[0] - M[0][1] * b[1]) * inv_det;
        x[1] = (-M[1][0] * b[0] + M[0][0] * b[1]) * inv_det;
        return std::isfinite(x[0]) && std::isfinite(x[1]);
    }
    // Damped least-squares fallback matching pinv semantics near singularity
    const double lam = 1e-9;
    const double a00 = M[0][0] * M[0][0] + M[1][0] * M[1][0] + lam;
    const double a01 = M[0][0] * M[0][1] + M[1][0] * M[1][1];
    const double a11 = M[0][1] * M[0][1] + M[1][1] * M[1][1] + lam;
    const double r0 = M[0][0] * b[0] + M[1][0] * b[1];
    const double r1 = M[0][1] * b[0] + M[1][1] * b[1];
    const double d2 = a00 * a11 - a01 * a01;
    if (std::abs(d2) < 1e-18) {
        x[0] = 0.0;
        x[1] = 0.0;
        return false;
    }
    x[0] = ( a11 * r0 - a01 * r1) / d2;
    x[1] = (-a01 * r0 + a00 * r1) / d2;
    return std::isfinite(x[0]) && std::isfinite(x[1]);
}

inline void rot_yx(double pitch, double roll, double R[3][3]) {
    const double cr = std::cos(roll), sr = std::sin(roll);
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    // R = Ry(pitch) * Rx(roll)
    R[0][0] = cp;      R[0][1] = sp * sr; R[0][2] = sp * cr;
    R[1][0] = 0.0;     R[1][1] = cr;      R[1][2] = -sr;
    R[2][0] = -sp;     R[2][1] = cp * sr; R[2][2] = cp * cr;
}

inline void mat3_vec3(const double R[3][3], const std::array<double, 3>& v, double out[3]) {
    out[0] = R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2];
    out[1] = R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2];
    out[2] = R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2];
}

inline void eval_fk_nn(double alpha1, double alpha2, double& out0, double& out1) {
    const double xp0 = (alpha1 - (-1.00541663)) * 0.795799136 - 1.0;
    const double xp1 = (alpha2 - (-1.00699282)) * 0.805658042 - 1.0;
    double y0 = 0.0, y1 = 0.0;
    for (int i = 0; i < 25; ++i) {
        const double net = kBa[i] * xp0 + kBa[25 + i] * xp1 + kFv[i];
        const double a = 2.0 / (std::exp(-2.0 * net) + 1.0) - 1.0;
        y0 += kCa[2 * i] * a;
        y1 += kCa[2 * i + 1] * a;
    }
    out0 = (y0 + kFv1[0] + 1.0) / kDenom0 + kFinalOff0;
    out1 = (y1 + kFv1[1] + 1.0) / kDenom1 + kFinalOff1;
}

inline bool solve_leg_j(double pitch, double roll, double alpha1, double alpha2,
                        const std::array<double, 3>& OP1, const std::array<double, 3>& OP2,
                        double ab_sign1, double ab_sign2,
                        const double qDotP[2], const double torP[2],
                        double J[2][2], double qDotS[2], double torS[2]) {
    double R[3][3];
    rot_yx(pitch, roll, R);
    double oP1[3], oP2[3];
    mat3_vec3(R, OP1, oP1);
    mat3_vec3(R, OP2, oP2);

    const double ca1 = std::cos(alpha1), sa1 = std::sin(alpha1);
    const double ca2 = std::cos(alpha2), sa2 = std::sin(alpha2);

    const double C1P1[3] = {oP1[0] + kBC * ca1, oP1[1] + ab_sign1 * kAB, oP1[2] - kOA1 - kBC * sa1};
    const double C2P2[3] = {oP2[0] + kBC * ca2, oP2[1] + ab_sign2 * kAB, oP2[2] - kOA2 - kBC * sa2};

    // ROmega[:, 0] = [0, 1, 0]^T, ROmega[:, 1] = [R00, R10, R20]^T
    // JP = -skew(oP) * ROmega = cross(ROmega[:, col], oP)
    auto col_cross = [](const double w[3], const double p[3], double out[3]) {
        // -(p x w) = w x p
        out[0] = w[1] * p[2] - w[2] * p[1];
        out[1] = w[2] * p[0] - w[0] * p[2];
        out[2] = w[0] * p[1] - w[1] * p[0];
    };
    const double w0[3] = {0.0, 1.0, 0.0};
    const double w1[3] = {R[0][0], R[1][0], R[2][0]};
    double jp1_0[3], jp1_1[3], jp2_0[3], jp2_1[3];
    col_cross(w0, oP1, jp1_0);
    col_cross(w1, oP1, jp1_1);
    col_cross(w0, oP2, jp2_0);
    col_cross(w1, oP2, jp2_1);

    const double B1C1_x = -kBC * ca1, B1C1_z = kBC * sa1;
    const double B2C2_x = -kBC * ca2, B2C2_z = kBC * sa2;

    const double denom1 = B1C1_z * C1P1[0] - B1C1_x * C1P1[2];
    const double denom2 = B2C2_z * C2P2[0] - B2C2_x * C2P2[2];
    if (std::abs(denom1) < 1e-12 || std::abs(denom2) < 1e-12) return false;

    auto dot3 = [](const double u[3], const double v[3]) {
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    };
    J[0][0] = dot3(C1P1, jp1_0) / denom1;
    J[0][1] = dot3(C1P1, jp1_1) / denom1;
    J[1][0] = dot3(C2P2, jp2_0) / denom2;
    J[1][1] = dot3(C2P2, jp2_1) / denom2;

    solve2x2(J, qDotP, qDotS);
    torS[0] = J[0][0] * torP[0] + J[1][0] * torP[1];
    torS[1] = J[0][1] * torP[0] + J[1][1] * torP[1];
    return std::isfinite(qDotS[0]) && std::isfinite(qDotS[1]) &&
           std::isfinite(torS[0]) && std::isfinite(torS[1]);
}

inline bool solve_leg_ik(double pitch, double roll,
                         const std::array<double, 3>& OP1, const std::array<double, 3>& OP2,
                         double ab_sign1, double ab_sign2,
                         double& alpha1_ref, double& alpha2_ref, double qP_ref[2]) {
    double R[3][3];
    rot_yx(pitch, roll, R);
    double oP1[3], oP2[3];
    mat3_vec3(R, OP1, oP1);
    mat3_vec3(R, OP2, oP2);

    const double a1 = -2.0 * oP1[0] * kBC;
    const double b1 = -2.0 * (kOA1 - oP1[2]) * kBC;
    const double dy1 = oP1[1] + ab_sign1 * kAB;
    const double dz1 = oP1[2] - kOA1;
    const double c1 = oP1[0] * oP1[0] + dy1 * dy1 + dz1 * dz1 + kBC * kBC - kC1P1 * kC1P1;

    const double a2 = -2.0 * oP2[0] * kBC;
    const double b2 = -2.0 * (kOA2 - oP2[2]) * kBC;
    const double dy2 = oP2[1] + ab_sign2 * kAB;
    const double dz2 = oP2[2] - kOA2;
    const double c2 = oP2[0] * oP2[0] + dy2 * dy2 + dz2 * dz2 + kBC * kBC - kC2P2 * kC2P2;

    const double ab1_sq = a1 * a1 + b1 * b1;
    const double ab2_sq = a2 * a2 + b2 * b2;
    const double disc1 = ab1_sq - c1 * c1;
    const double disc2 = ab2_sq - c2 * c2;
    if (disc1 < 0.0 || disc2 < 0.0 || ab1_sq < 1e-18 || ab2_sq < 1e-18) return false;

    const double sqrt1 = std::sqrt(disc1);
    const double sqrt2 = std::sqrt(disc2);
    const double cs11 = (a1 * c1 + b1 * sqrt1) / ab1_sq;
    const double cs12 = (a1 * c1 - b1 * sqrt1) / ab1_sq;
    const double cs21 = (a2 * c2 + b2 * sqrt2) / ab2_sq;
    const double cs22 = (a2 * c2 - b2 * sqrt2) / ab2_sq;
    if (std::abs(cs11) > 1.0 || std::abs(cs12) > 1.0 ||
        std::abs(cs21) > 1.0 || std::abs(cs22) > 1.0) {
        return false;
    }

    auto pick_alpha = [](double a, double b, double c, double csA, double csB, double& out) -> bool {
        const double acA = std::acos(csA);
        const double acB = std::acos(csB);
        const double cands[4] = {acA, -acA, acB, -acB};
        for (double al : cands) {
            if (al >= -0.5 * kPi && al <= 0.5 * kPi) {
                if (std::abs(a * std::cos(al) + b * std::sin(al) - c) <= 1e-7) {
                    out = al;
                    return true;
                }
            }
        }
        return false;
    };

    if (!pick_alpha(a1, b1, c1, cs11, cs12, alpha1_ref)) return false;
    if (!pick_alpha(a2, b2, c2, cs21, cs22, alpha2_ref)) return false;

    qP_ref[0] = alpha1_ref - kAlphaOffset;
    qP_ref[1] = alpha2_ref - kAlphaOffset;
    return std::isfinite(qP_ref[0]) && std::isfinite(qP_ref[1]);
}

}  // namespace

class FuncSPTrans {
public:
    FuncSPTrans() {
        JLeft_[0][0] = 1.0; JLeft_[0][1] = 0.0; JLeft_[1][0] = 0.0; JLeft_[1][1] = 1.0;
        JRight_[0][0] = 1.0; JRight_[0][1] = 0.0; JRight_[1][0] = 0.0; JRight_[1][1] = 1.0;
    }

    bool set_p_est(const py::array_t<double, py::array::c_style | py::array::forcecast>& qP,
                   const py::array_t<double, py::array::c_style | py::array::forcecast>& qDotP,
                   const py::array_t<double, py::array::c_style | py::array::forcecast>& torP) {
        double q[4], qd[4], tau[4];
        read_vec4(qP, q);
        read_vec4(qDotP, qd);
        read_vec4(torP, tau);
        if (!all_finite4(q) || !all_finite4(qd) || !all_finite4(tau)) {
            last_fk_ok_ = false;
            return false;
        }
        alpha1_l_est_ = q[0] + kAlphaOffset;
        alpha2_l_est_ = q[1] + kAlphaOffset;
        alpha1_r_est_ = q[2] + kAlphaOffset;
        alpha2_r_est_ = q[3] + kAlphaOffset;
        qP_l_est_[0] = q[0]; qP_l_est_[1] = q[1];
        qP_r_est_[0] = q[2]; qP_r_est_[1] = q[3];
        qDotP_l_est_[0] = qd[0]; qDotP_l_est_[1] = qd[1];
        qDotP_r_est_[0] = qd[2]; qDotP_r_est_[1] = qd[3];
        torP_l_est_[0] = tau[0]; torP_l_est_[1] = tau[1];
        torP_r_est_[0] = tau[2]; torP_r_est_[1] = tau[3];
        last_fk_ok_ = true;
        return true;
    }

    bool calcFK() {
        if (!last_fk_ok_) return false;
        double o0 = 0.0, o1 = 0.0;
        eval_fk_nn(alpha1_l_est_, alpha2_l_est_, o0, o1);
        roll_l_est_ = -o0;
        pitch_l_est_ = o1;

        eval_fk_nn(alpha1_r_est_, alpha2_r_est_, o0, o1);
        roll_r_est_ = o0;
        pitch_r_est_ = o1;

        last_fk_ok_ = std::isfinite(roll_l_est_) && std::isfinite(pitch_l_est_) &&
                      std::isfinite(roll_r_est_) && std::isfinite(pitch_r_est_);
        return last_fk_ok_;
    }

    bool calcIK() {
        if (!last_fk_ok_) return false;
        const bool ok_l = solve_leg_j(pitch_l_est_, roll_l_est_, alpha1_l_est_, alpha2_l_est_,
                                      kOP1Left, kOP2Left, +1.0, -1.0,
                                      qDotP_l_est_, torP_l_est_, JLeft_, qDotS_l_est_, torS_l_est_);
        const bool ok_r = solve_leg_j(pitch_r_est_, roll_r_est_, alpha1_r_est_, alpha2_r_est_,
                                      kOP1Right, kOP2Right, -1.0, +1.0,
                                      qDotP_r_est_, torP_r_est_, JRight_, qDotS_r_est_, torS_r_est_);
        last_fk_ok_ = ok_l && ok_r;
        return last_fk_ok_;
    }

    py::tuple get_s_state_tuple() const {
        const double q[4] = {pitch_l_est_ + kPitchOffset, roll_l_est_,
                             pitch_r_est_ + kPitchOffset, roll_r_est_};
        const double qd[4] = {qDotS_l_est_[0], qDotS_l_est_[1], qDotS_r_est_[0], qDotS_r_est_[1]};
        const double tau[4] = {torS_l_est_[0], torS_l_est_[1], torS_r_est_[0], torS_r_est_[1]};
        const bool ok = last_fk_ok_ && all_finite4(q) && all_finite4(qd) && all_finite4(tau);
        return py::make_tuple(ok, make_vec4(q), make_vec4(qd), make_vec4(tau));
    }

    bool get_s_state_inplace(py::array_t<double> qS, py::array_t<double> qDotS, py::array_t<double> torS) const {
        if (qS.size() != 4 || qDotS.size() != 4 || torS.size() != 4) {
            throw std::invalid_argument("Expected 4-element output arrays");
        }
        double* qp = qS.mutable_data();
        double* qdp = qDotS.mutable_data();
        double* tp = torS.mutable_data();
        qp[0] = pitch_l_est_ + kPitchOffset; qp[1] = roll_l_est_;
        qp[2] = pitch_r_est_ + kPitchOffset; qp[3] = roll_r_est_;
        qdp[0] = qDotS_l_est_[0]; qdp[1] = qDotS_l_est_[1];
        qdp[2] = qDotS_r_est_[0]; qdp[3] = qDotS_r_est_[1];
        tp[0] = torS_l_est_[0]; tp[1] = torS_l_est_[1];
        tp[2] = torS_r_est_[0]; tp[3] = torS_r_est_[1];
        return last_fk_ok_ && all_finite4(qp) && all_finite4(qdp) && all_finite4(tp);
    }

    bool set_s_des(const py::array_t<double, py::array::c_style | py::array::forcecast>& qS,
                   const py::array_t<double, py::array::c_style | py::array::forcecast>& qDotS,
                   const py::array_t<double, py::array::c_style | py::array::forcecast>& torS) {
        double q[4], qd[4], tau[4];
        read_vec4(qS, q);
        read_vec4(qDotS, qd);
        read_vec4(torS, tau);
        if (!all_finite4(q) || !all_finite4(qd) || !all_finite4(tau)) {
            last_ik_ok_ = false;
            return false;
        }
        pitch_l_ref_ = q[0] - kPitchOffset;
        roll_l_ref_ = q[1];
        pitch_r_ref_ = q[2] - kPitchOffset;
        roll_r_ref_ = q[3];
        qDotS_l_ref_[0] = qd[0]; qDotS_l_ref_[1] = qd[1];
        qDotS_r_ref_[0] = qd[2]; qDotS_r_ref_[1] = qd[3];
        torS_l_ref_[0] = tau[0]; torS_l_ref_[1] = tau[1];
        torS_r_ref_[0] = tau[2]; torS_r_ref_[1] = tau[3];
        last_ik_ok_ = true;
        return true;
    }

    bool calc_joint_pos_ref() {
        if (!last_ik_ok_) return false;
        const bool ok_l = solve_leg_ik(pitch_l_ref_, roll_l_ref_, kOP1Left, kOP2Left, +1.0, -1.0,
                                       alpha1_l_ref_, alpha2_l_ref_, qP_l_ref_);
        const bool ok_r = solve_leg_ik(pitch_r_ref_, roll_r_ref_, kOP1Right, kOP2Right, -1.0, +1.0,
                                       alpha1_r_ref_, alpha2_r_ref_, qP_r_ref_);
        last_ik_ok_ = ok_l && ok_r;
        return last_ik_ok_;
    }

    bool calc_joint_tor_des() {
        if (!last_ik_ok_) {
            last_tor_ok_ = false;
            return false;
        }
        const double JLT[2][2] = {{JLeft_[0][0], JLeft_[1][0]}, {JLeft_[0][1], JLeft_[1][1]}};
        const double JRT[2][2] = {{JRight_[0][0], JRight_[1][0]}, {JRight_[0][1], JRight_[1][1]}};
        const bool ok_l = solve2x2(JLT, torS_l_ref_, torP_l_ref_);
        const bool ok_r = solve2x2(JRT, torS_r_ref_, torP_r_ref_);
        qDotP_l_ref_[0] = JLeft_[0][0] * qDotS_l_ref_[0] + JLeft_[0][1] * qDotS_l_ref_[1];
        qDotP_l_ref_[1] = JLeft_[1][0] * qDotS_l_ref_[0] + JLeft_[1][1] * qDotS_l_ref_[1];
        qDotP_r_ref_[0] = JRight_[0][0] * qDotS_r_ref_[0] + JRight_[0][1] * qDotS_r_ref_[1];
        qDotP_r_ref_[1] = JRight_[1][0] * qDotS_r_ref_[0] + JRight_[1][1] * qDotS_r_ref_[1];

        for (int i = 0; i < 2; ++i) {
            torP_l_ref_[i] = std::clamp(torP_l_ref_[i], -50.0, 50.0);
            torP_r_ref_[i] = std::clamp(torP_r_ref_[i], -50.0, 50.0);
        }
        last_tor_ok_ = ok_l && ok_r;
        return last_tor_ok_;
    }

    py::tuple get_p_des_tuple() const {
        const double q[4] = {qP_l_ref_[0], qP_l_ref_[1], qP_r_ref_[0], qP_r_ref_[1]};
        const double qd[4] = {qDotP_l_ref_[0], qDotP_l_ref_[1], qDotP_r_ref_[0], qDotP_r_ref_[1]};
        const double tau[4] = {torP_l_ref_[0], torP_l_ref_[1], torP_r_ref_[0], torP_r_ref_[1]};
        const bool ok = last_ik_ok_ && last_tor_ok_ && all_finite4(q) && all_finite4(qd) && all_finite4(tau);
        return py::make_tuple(ok, make_vec4(q), make_vec4(qd), make_vec4(tau));
    }

    bool get_p_des_inplace(py::array_t<double> qP, py::array_t<double> qDotP, py::array_t<double> torP) const {
        if (qP.size() != 4 || qDotP.size() != 4 || torP.size() != 4) {
            throw std::invalid_argument("Expected 4-element output arrays");
        }
        double* qp = qP.mutable_data();
        double* qdp = qDotP.mutable_data();
        double* tp = torP.mutable_data();
        qp[0] = qP_l_ref_[0]; qp[1] = qP_l_ref_[1]; qp[2] = qP_r_ref_[0]; qp[3] = qP_r_ref_[1];
        qdp[0] = qDotP_l_ref_[0]; qdp[1] = qDotP_l_ref_[1]; qdp[2] = qDotP_r_ref_[0]; qdp[3] = qDotP_r_ref_[1];
        tp[0] = torP_l_ref_[0]; tp[1] = torP_l_ref_[1]; tp[2] = torP_r_ref_[0]; tp[3] = torP_r_ref_[1];
        return last_ik_ok_ && last_tor_ok_ && all_finite4(qp) && all_finite4(qdp) && all_finite4(tp);
    }

private:
    bool last_fk_ok_ = true;
    bool last_ik_ok_ = true;
    bool last_tor_ok_ = true;

    double roll_l_est_ = 0.0, pitch_l_est_ = 0.0;
    double alpha1_l_est_ = kAlphaOffset, alpha2_l_est_ = kAlphaOffset;
    double roll_r_est_ = 0.0, pitch_r_est_ = 0.0;
    double alpha1_r_est_ = kAlphaOffset, alpha2_r_est_ = kAlphaOffset;

    double roll_l_ref_ = 0.0, pitch_l_ref_ = 0.0;
    double alpha1_l_ref_ = kAlphaOffset, alpha2_l_ref_ = kAlphaOffset;
    double roll_r_ref_ = 0.0, pitch_r_ref_ = 0.0;
    double alpha1_r_ref_ = kAlphaOffset, alpha2_r_ref_ = kAlphaOffset;

    double qP_l_est_[2] = {0.0, 0.0}, qDotP_l_est_[2] = {0.0, 0.0}, torP_l_est_[2] = {0.0, 0.0};
    double qP_r_est_[2] = {0.0, 0.0}, qDotP_r_est_[2] = {0.0, 0.0}, torP_r_est_[2] = {0.0, 0.0};
    double qDotS_l_est_[2] = {0.0, 0.0}, torS_l_est_[2] = {0.0, 0.0};
    double qDotS_r_est_[2] = {0.0, 0.0}, torS_r_est_[2] = {0.0, 0.0};

    double qP_l_ref_[2] = {0.0, 0.0}, qDotP_l_ref_[2] = {0.0, 0.0}, torP_l_ref_[2] = {0.0, 0.0};
    double qP_r_ref_[2] = {0.0, 0.0}, qDotP_r_ref_[2] = {0.0, 0.0}, torP_r_ref_[2] = {0.0, 0.0};
    double qDotS_l_ref_[2] = {0.0, 0.0}, torS_l_ref_[2] = {0.0, 0.0};
    double qDotS_r_ref_[2] = {0.0, 0.0}, torS_r_ref_[2] = {0.0, 0.0};

    double JLeft_[2][2];
    double JRight_[2][2];
};

PYBIND11_MODULE(sptlib_python, m) {
    m.doc() = "Native C++17 Tiangong 3 parallel ankle kinematics (aarch64/x86_64 drop-in sptlib_python)";
    m.attr("__version__") = "0.1.0";
    m.attr("__backend__") = "sptlib_cpp17_native";

    py::class_<FuncSPTrans>(m, "funcSPTrans")
        .def(py::init<>())
        .def("set_p_est", &FuncSPTrans::set_p_est)
        .def("calcFK", &FuncSPTrans::calcFK)
        .def("calc_fk", &FuncSPTrans::calcFK)
        .def("calcIK", &FuncSPTrans::calcIK)
        .def("calc_ik", &FuncSPTrans::calcIK)
        .def("get_s_state", &FuncSPTrans::get_s_state_tuple)
        .def("get_s_state", &FuncSPTrans::get_s_state_inplace)
        .def("set_s_des", &FuncSPTrans::set_s_des)
        .def("calc_joint_pos_ref", &FuncSPTrans::calc_joint_pos_ref)
        .def("calc_joint_tor_des", &FuncSPTrans::calc_joint_tor_des)
        .def("get_p_des", &FuncSPTrans::get_p_des_tuple)
        .def("get_p_des", &FuncSPTrans::get_p_des_inplace);
}
