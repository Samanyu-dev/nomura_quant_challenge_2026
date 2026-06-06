#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double DAYS_IN_YEAR = 360.0;
constexpr double NOTIONAL = 100.0;

struct Curve {
    std::vector<double> discount_factors;
    std::vector<std::vector<double>> node_rate_sensitivity;
};

struct InputData {
    std::vector<std::string> maturities_raw;
    std::vector<double> cash_rates;
    std::vector<double> swap_rates;
    int query_days = 0;
    double fixed_rate = 0.0;
    std::string swap_maturity;
    std::string fixed_frequency;
    std::string floating_frequency;
};

double day_count_fraction(double end_day, double start_day = 0.0) {
    return (end_day - start_day) / DAYS_IN_YEAR;
}

std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> cells;
    std::stringstream stream(line);
    std::string cell;
    while (std::getline(stream, cell, ',')) {
        cells.push_back(trim(cell));
    }
    return cells;
}

int parse_maturity(const std::string& raw_value) {
    const std::string value = trim(raw_value);
    if (value.size() < 2) {
        throw std::invalid_argument("Invalid maturity: " + value);
    }
    const int amount = std::stoi(value.substr(0, value.size() - 1));
    const char unit = static_cast<char>(std::toupper(value.back()));
    if (unit == 'D') {
        return amount;
    }
    if (unit == 'W') {
        return amount * 7;
    }
    if (unit == 'M') {
        return amount * 30;
    }
    if (unit == 'Y') {
        return amount * 360;
    }
    throw std::invalid_argument("Unsupported maturity: " + value);
}

int parse_frequency(const std::string& raw_value) {
    std::string value = trim(raw_value);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    if (value.empty() || value.back() != 'm') {
        throw std::invalid_argument("Unsupported frequency: " + value);
    }
    return std::stoi(value.substr(0, value.size() - 1)) * 30;
}

std::vector<int> payment_schedule(int period_days, int maturity_days) {
    std::vector<int> payment_days;
    for (int payment_day = period_days; payment_day < maturity_days; payment_day += period_days) {
        payment_days.push_back(payment_day);
    }
    if (payment_days.empty() || payment_days.back() != maturity_days) {
        payment_days.push_back(maturity_days);
    }
    return payment_days;
}

double interpolate_linear(double query_day, const std::vector<int>& node_days, const std::vector<double>& discount_factors) {
    if (query_day <= node_days.front()) {
        return std::exp(std::log(discount_factors.front()) * query_day / node_days.front());
    }
    if (query_day >= node_days.back()) {
        return discount_factors.back();
    }
    for (std::size_t segment = 0; segment + 1 < node_days.size(); ++segment) {
        if (node_days[segment] <= query_day && query_day <= node_days[segment + 1]) {
            const double alpha = (query_day - node_days[segment]) / (node_days[segment + 1] - node_days[segment]);
            const double log_discount = std::log(discount_factors[segment])
                + alpha * (std::log(discount_factors[segment + 1]) - std::log(discount_factors[segment]));
            return std::exp(log_discount);
        }
    }
    throw std::runtime_error("Linear interpolation failed");
}

std::tuple<double, double, double> quadratic_coefficients(
    double left_day,
    double left_value,
    double center_day,
    double center_value,
    double right_day,
    double right_value
) {
    const double left_delta = left_day - center_day;
    const double right_delta = right_day - center_day;
    const double left_residual = left_value - center_value;
    const double right_residual = right_value - center_value;
    const double determinant = left_delta * left_delta * right_delta - right_delta * right_delta * left_delta;
    if (std::abs(determinant) < 1e-15) {
        const double slope = std::abs(right_day - left_day) > 1e-15 ? (right_value - left_value) / (right_day - left_day) : 0.0;
        return {0.0, slope, center_value};
    }
    const double quadratic = (left_residual * right_delta - right_residual * left_delta) / determinant;
    const double linear = std::abs(left_delta) > 1e-15
        ? (left_residual - quadratic * left_delta * left_delta) / left_delta
        : (right_residual - quadratic * right_delta * right_delta) / right_delta;
    return {quadratic, linear, center_value};
}

double evaluate_quadratic(double query_day, double center_day, double quadratic, double linear, double constant) {
    const double delta = query_day - center_day;
    return quadratic * delta * delta + linear * delta + constant;
}

double interpolate_aq(double query_day, const std::vector<int>& node_days, const std::vector<double>& discount_factors) {
    std::vector<double> log_discounts;
    log_discounts.reserve(discount_factors.size());
    for (const double discount_factor : discount_factors) {
        log_discounts.push_back(std::log(discount_factor));
    }

    if (query_day <= node_days.front()) {
        return std::exp(log_discounts.front() * query_day / node_days.front());
    }
    if (query_day >= node_days.back()) {
        return discount_factors.back();
    }

    std::size_t segment = 0;
    while (!(node_days[segment] <= query_day && query_day <= node_days[segment + 1])) {
        ++segment;
    }
    if (segment == 0) {
        const double alpha = (query_day - node_days[0]) / (node_days[1] - node_days[0]);
        return std::exp(log_discounts[0] + alpha * (log_discounts[1] - log_discounts[0]));
    }

    const auto [left_quadratic, left_linear, left_constant] = quadratic_coefficients(
        node_days[segment - 1],
        log_discounts[segment - 1],
        node_days[segment],
        log_discounts[segment],
        node_days[segment + 1],
        log_discounts[segment + 1]
    );

    double right_quadratic = 0.0;
    double right_linear = 0.0;
    double right_constant = 0.0;
    if (segment + 2 < node_days.size()) {
        std::tie(right_quadratic, right_linear, right_constant) = quadratic_coefficients(
            node_days[segment],
            log_discounts[segment],
            node_days[segment + 1],
            log_discounts[segment + 1],
            node_days[segment + 2],
            log_discounts[segment + 2]
        );
    } else {
        right_linear = (log_discounts[segment + 1] - log_discounts[segment]) / (node_days[segment + 1] - node_days[segment]);
        right_constant = log_discounts[segment];
    }

    const double weight = (node_days[segment + 1] - query_day) / (node_days[segment + 1] - node_days[segment]);
    const double log_discount = weight * evaluate_quadratic(query_day, node_days[segment], left_quadratic, left_linear, left_constant)
        + (1.0 - weight) * evaluate_quadratic(query_day, node_days[segment + 1], right_quadratic, right_linear, right_constant);
    return std::exp(log_discount);
}

std::vector<double> quadratic_basis(
    double query_day,
    double left_day,
    double center_day,
    double right_day
) {
    std::vector<double> basis_values;
    basis_values.reserve(3);
    for (int basis_index = 0; basis_index < 3; ++basis_index) {
        const double left_value = basis_index == 0 ? 1.0 : 0.0;
        const double center_value = basis_index == 1 ? 1.0 : 0.0;
        const double right_value = basis_index == 2 ? 1.0 : 0.0;
        const auto [quadratic, linear, constant] = quadratic_coefficients(
            left_day,
            left_value,
            center_day,
            center_value,
            right_day,
            right_value
        );
        basis_values.push_back(evaluate_quadratic(query_day, center_day, quadratic, linear, constant));
    }
    return basis_values;
}

double linear_node_sensitivity(
    double query_day,
    const std::vector<int>& node_days,
    const std::vector<double>& discount_factors,
    std::size_t node_index
) {
    if (query_day <= node_days.front()) {
        if (node_index == 0) {
            const double discount = interpolate_linear(query_day, node_days, discount_factors);
            return discount * (query_day / node_days.front()) / discount_factors.front();
        }
        return 0.0;
    }
    if (query_day >= node_days.back()) {
        return node_index + 1 == node_days.size() ? 1.0 : 0.0;
    }
    for (std::size_t segment = 0; segment + 1 < node_days.size(); ++segment) {
        if (node_days[segment] <= query_day && query_day <= node_days[segment + 1]) {
            const double alpha = (query_day - node_days[segment]) / (node_days[segment + 1] - node_days[segment]);
            const double discount = interpolate_linear(query_day, node_days, discount_factors);
            if (node_index == segment) {
                return (1.0 - alpha) * discount / discount_factors[segment];
            }
            if (node_index == segment + 1) {
                return alpha * discount / discount_factors[segment + 1];
            }
            return 0.0;
        }
    }
    return 0.0;
}

double aq_node_sensitivity(
    double query_day,
    const std::vector<int>& node_days,
    const std::vector<double>& discount_factors,
    std::size_t node_index
) {
    if (query_day <= node_days.front()) {
        if (node_index == 0) {
            const double discount = interpolate_aq(query_day, node_days, discount_factors);
            return discount * (query_day / node_days.front()) / discount_factors.front();
        }
        return 0.0;
    }
    if (query_day >= node_days.back()) {
        return node_index + 1 == node_days.size() ? 1.0 : 0.0;
    }

    std::size_t segment = 0;
    while (!(node_days[segment] <= query_day && query_day <= node_days[segment + 1])) {
        ++segment;
    }

    double log_basis = 0.0;
    if (segment == 0) {
        const double alpha = (query_day - node_days[0]) / (node_days[1] - node_days[0]);
        if (node_index == 0) {
            log_basis = 1.0 - alpha;
        } else if (node_index == 1) {
            log_basis = alpha;
        }
    } else {
        const double weight = (node_days[segment + 1] - query_day) / (node_days[segment + 1] - node_days[segment]);
        const std::vector<double> left_basis = quadratic_basis(
            query_day,
            node_days[segment - 1],
            node_days[segment],
            node_days[segment + 1]
        );
        if (node_index == segment - 1) {
            log_basis += weight * left_basis[0];
        } else if (node_index == segment) {
            log_basis += weight * left_basis[1];
        } else if (node_index == segment + 1) {
            log_basis += weight * left_basis[2];
        }

        if (segment + 2 < node_days.size()) {
            const std::vector<double> right_basis = quadratic_basis(
                query_day,
                node_days[segment],
                node_days[segment + 1],
                node_days[segment + 2]
            );
            if (node_index == segment) {
                log_basis += (1.0 - weight) * right_basis[0];
            } else if (node_index == segment + 1) {
                log_basis += (1.0 - weight) * right_basis[1];
            } else if (node_index == segment + 2) {
                log_basis += (1.0 - weight) * right_basis[2];
            }
        } else {
            const double denominator = node_days[segment + 1] - node_days[segment];
            const double slope_basis = (query_day - node_days[segment + 1]) / denominator;
            if (node_index == segment) {
                log_basis += (1.0 - weight) * (1.0 - slope_basis);
            } else if (node_index == segment + 1) {
                log_basis += (1.0 - weight) * slope_basis;
            }
        }
    }

    const double discount = interpolate_aq(query_day, node_days, discount_factors);
    return discount * log_basis / discount_factors[node_index];
}

std::vector<double> build_cash_curve(const std::vector<int>& maturities, const std::vector<double>& cash_rates) {
    std::vector<double> discount_factors;
    discount_factors.reserve(maturities.size());
    for (std::size_t index = 0; index < maturities.size(); ++index) {
        discount_factors.push_back(1.0 / (1.0 + cash_rates[index] * day_count_fraction(maturities[index])));
    }
    return discount_factors;
}

Curve bootstrap_swap_curve(const std::vector<int>& maturities, const std::vector<double>& swap_rates) {
    const std::size_t node_count = maturities.size();
    Curve curve;
    curve.discount_factors.assign(node_count, 0.0);
    curve.node_rate_sensitivity.assign(node_count, std::vector<double>(node_count, 0.0));

    for (std::size_t node_index = 0; node_index < node_count; ++node_index) {
        const int maturity = maturities[node_index];
        const double rate = swap_rates[node_index];
        if (maturity <= 180) {
            const double discount = 1.0 / (1.0 + rate * day_count_fraction(maturity));
            curve.discount_factors[node_index] = discount;
            curve.node_rate_sensitivity[node_index][node_index] = -day_count_fraction(maturity) * discount * discount;
            continue;
        }

        const std::vector<int> schedule = payment_schedule(180, maturity);
        double annuity = 0.0;
        std::vector<double> annuity_rate_sensitivity(node_count, 0.0);
        std::vector<int> known_maturities(maturities.begin(), maturities.begin() + static_cast<long>(node_index));
        std::vector<double> known_discounts(curve.discount_factors.begin(), curve.discount_factors.begin() + static_cast<long>(node_index));

        for (std::size_t payment_index = 0; payment_index + 1 < schedule.size(); ++payment_index) {
            const int payment_day = schedule[payment_index];
            const int previous_day = payment_index == 0 ? 0 : schedule[payment_index - 1];
            const double accrual = day_count_fraction(payment_day, previous_day);

            auto exact_node = std::find(known_maturities.begin(), known_maturities.end(), payment_day);
            if (exact_node != known_maturities.end()) {
                const std::size_t exact_index = static_cast<std::size_t>(std::distance(known_maturities.begin(), exact_node));
                annuity += curve.discount_factors[exact_index] * accrual;
                for (std::size_t rate_index = 0; rate_index < node_count; ++rate_index) {
                    annuity_rate_sensitivity[rate_index] += curve.node_rate_sensitivity[exact_index][rate_index] * accrual;
                }
            } else {
                const double interpolated_discount = interpolate_linear(payment_day, known_maturities, known_discounts);
                annuity += interpolated_discount * accrual;
                for (std::size_t prior_node = 0; prior_node < node_index; ++prior_node) {
                    const double interpolation_sensitivity = linear_node_sensitivity(payment_day, known_maturities, known_discounts, prior_node);
                    for (std::size_t rate_index = 0; rate_index < node_count; ++rate_index) {
                        annuity_rate_sensitivity[rate_index] += interpolation_sensitivity
                            * curve.node_rate_sensitivity[prior_node][rate_index]
                            * accrual;
                    }
                }
            }
        }

        const int terminal_previous_day = schedule[schedule.size() - 2];
        const double terminal_accrual = day_count_fraction(maturity, terminal_previous_day);
        const double numerator = 1.0 - rate * annuity;
        const double denominator = 1.0 + rate * terminal_accrual;
        curve.discount_factors[node_index] = numerator / denominator;

        for (std::size_t rate_index = 0; rate_index < node_count; ++rate_index) {
            const double numerator_derivative = (rate_index == node_index ? -annuity : 0.0) - rate * annuity_rate_sensitivity[rate_index];
            const double denominator_derivative = rate_index == node_index ? terminal_accrual : 0.0;
            curve.node_rate_sensitivity[node_index][rate_index] =
                (numerator_derivative * denominator - numerator * denominator_derivative) / (denominator * denominator);
        }
    }
    return curve;
}

double swap_pv(
    double fixed_rate,
    const std::vector<int>& fixed_times,
    const std::vector<int>& floating_times,
    const std::vector<int>& node_days,
    const std::vector<double>& discount_factors,
    const std::function<double(double, const std::vector<int>&, const std::vector<double>&)>& interpolate
) {
    double floating_value = 0.0;
    for (std::size_t payment_index = 0; payment_index < floating_times.size(); ++payment_index) {
        const double previous_discount = payment_index == 0 ? 1.0 : interpolate(floating_times[payment_index - 1], node_days, discount_factors);
        const double current_discount = interpolate(floating_times[payment_index], node_days, discount_factors);
        floating_value += NOTIONAL * (previous_discount - current_discount);
    }

    double fixed_value = 0.0;
    for (std::size_t payment_index = 0; payment_index < fixed_times.size(); ++payment_index) {
        const int previous_day = payment_index == 0 ? 0 : fixed_times[payment_index - 1];
        fixed_value += NOTIONAL
            * fixed_rate
            * day_count_fraction(fixed_times[payment_index], previous_day)
            * interpolate(fixed_times[payment_index], node_days, discount_factors);
    }
    return floating_value - fixed_value;
}

double par_swap_rate(
    const std::vector<int>& fixed_times,
    const std::vector<int>& floating_times,
    const std::vector<int>& node_days,
    const std::vector<double>& discount_factors,
    const std::function<double(double, const std::vector<int>&, const std::vector<double>&)>& interpolate
) {
    double floating_value = 0.0;
    for (std::size_t payment_index = 0; payment_index < floating_times.size(); ++payment_index) {
        const double previous_discount = payment_index == 0 ? 1.0 : interpolate(floating_times[payment_index - 1], node_days, discount_factors);
        const double current_discount = interpolate(floating_times[payment_index], node_days, discount_factors);
        floating_value += NOTIONAL * (previous_discount - current_discount);
    }

    double annuity = 0.0;
    for (std::size_t payment_index = 0; payment_index < fixed_times.size(); ++payment_index) {
        const int previous_day = payment_index == 0 ? 0 : fixed_times[payment_index - 1];
        annuity += NOTIONAL
            * day_count_fraction(fixed_times[payment_index], previous_day)
            * interpolate(fixed_times[payment_index], node_days, discount_factors);
    }
    return floating_value / annuity;
}

double pv_node_sensitivity(
    std::size_t node_index,
    const std::vector<int>& node_days,
    const std::vector<double>& discount_factors,
    const std::vector<int>& fixed_times,
    const std::vector<int>& floating_times,
    double fixed_rate,
    const std::function<double(double, const std::vector<int>&, const std::vector<double>&, std::size_t)>& node_sensitivity
) {
    double value = 0.0;
    for (std::size_t payment_index = 0; payment_index < floating_times.size(); ++payment_index) {
        if (payment_index > 0) {
            value += NOTIONAL * node_sensitivity(floating_times[payment_index - 1], node_days, discount_factors, node_index);
        }
        value -= NOTIONAL * node_sensitivity(floating_times[payment_index], node_days, discount_factors, node_index);
    }
    for (std::size_t payment_index = 0; payment_index < fixed_times.size(); ++payment_index) {
        const int previous_day = payment_index == 0 ? 0 : fixed_times[payment_index - 1];
        value -= NOTIONAL
            * fixed_rate
            * day_count_fraction(fixed_times[payment_index], previous_day)
            * node_sensitivity(fixed_times[payment_index], node_days, discount_factors, node_index);
    }
    return value;
}

std::vector<double> cash_risks(
    const std::vector<int>& maturities,
    const std::vector<double>& cash_rates,
    const std::vector<double>& cash_discounts,
    const std::vector<int>& fixed_times,
    const std::vector<int>& floating_times,
    double fixed_rate,
    const std::function<double(double, const std::vector<int>&, const std::vector<double>&, std::size_t)>& node_sensitivity
) {
    std::vector<double> risks;
    risks.reserve(maturities.size());
    for (std::size_t node_index = 0; node_index < maturities.size(); ++node_index) {
        (void)cash_rates;
        const double node_rate_sensitivity = -day_count_fraction(maturities[node_index]) * cash_discounts[node_index] * cash_discounts[node_index];
        risks.push_back(pv_node_sensitivity(
            node_index,
            maturities,
            cash_discounts,
            fixed_times,
            floating_times,
            fixed_rate,
            node_sensitivity
        ) * node_rate_sensitivity);
    }
    return risks;
}

std::vector<double> swap_risks(
    const std::vector<int>& maturities,
    const Curve& swap_curve,
    const std::vector<int>& fixed_times,
    const std::vector<int>& floating_times,
    double fixed_rate,
    const std::function<double(double, const std::vector<int>&, const std::vector<double>&, std::size_t)>& node_sensitivity
) {
    std::vector<double> risks(maturities.size(), 0.0);
    for (std::size_t rate_index = 0; rate_index < maturities.size(); ++rate_index) {
        double total = 0.0;
        for (std::size_t node_index = 0; node_index < maturities.size(); ++node_index) {
            total += pv_node_sensitivity(
                node_index,
                maturities,
                swap_curve.discount_factors,
                fixed_times,
                floating_times,
                fixed_rate,
                node_sensitivity
            ) * swap_curve.node_rate_sensitivity[node_index][rate_index];
        }
        risks[rate_index] = total;
    }
    return risks;
}

InputData parse_input(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Could not open input file: " + path);
    }

    std::vector<std::vector<std::string>> rows;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && static_cast<unsigned char>(line[0]) == 0xEF) {
            line.erase(0, 3);
        }
        std::vector<std::string> cells = split_csv_line(line);
        const bool has_value = std::any_of(cells.begin(), cells.end(), [](const std::string& cell) {
            return !cell.empty();
        });
        if (has_value) {
            rows.push_back(cells);
        }
    }

    const int node_count = std::stoi(rows.at(0).at(0));
    InputData data;
    for (int row_index = 1; row_index <= node_count; ++row_index) {
        data.maturities_raw.push_back(rows.at(row_index).at(0));
        data.cash_rates.push_back(std::stod(rows.at(row_index).at(1)) / 100.0);
        data.swap_rates.push_back(std::stod(rows.at(row_index).at(2)) / 100.0);
    }
    data.query_days = static_cast<int>(std::stod(rows.at(node_count + 1).at(0)));
    data.fixed_rate = std::stod(rows.at(node_count + 2).at(0)) / 100.0;
    data.swap_maturity = rows.at(node_count + 2).at(1);
    data.fixed_frequency = rows.at(node_count + 2).at(2);
    data.floating_frequency = rows.at(node_count + 2).at(3);
    return data;
}

std::vector<std::vector<double>> solve(const std::string& input_path, const std::string& output_path) {
    const InputData data = parse_input(input_path);
    std::vector<int> maturities;
    maturities.reserve(data.maturities_raw.size());
    for (const std::string& maturity : data.maturities_raw) {
        maturities.push_back(parse_maturity(maturity));
    }

    const std::vector<int> fixed_times = payment_schedule(parse_frequency(data.fixed_frequency), parse_maturity(data.swap_maturity));
    const std::vector<int> floating_times = payment_schedule(parse_frequency(data.floating_frequency), parse_maturity(data.swap_maturity));
    const std::vector<double> cash_discounts = build_cash_curve(maturities, data.cash_rates);
    const Curve swap_curve = bootstrap_swap_curve(maturities, data.swap_rates);

    std::vector<std::vector<double>> rows;
    rows.push_back({
        interpolate_linear(data.query_days, maturities, cash_discounts),
        interpolate_aq(data.query_days, maturities, cash_discounts),
        interpolate_linear(data.query_days, maturities, swap_curve.discount_factors),
        interpolate_aq(data.query_days, maturities, swap_curve.discount_factors),
    });
    rows.push_back({
        swap_pv(data.fixed_rate, fixed_times, floating_times, maturities, cash_discounts, interpolate_linear),
        swap_pv(data.fixed_rate, fixed_times, floating_times, maturities, cash_discounts, interpolate_aq),
        swap_pv(data.fixed_rate, fixed_times, floating_times, maturities, swap_curve.discount_factors, interpolate_linear),
        swap_pv(data.fixed_rate, fixed_times, floating_times, maturities, swap_curve.discount_factors, interpolate_aq),
    });
    rows.push_back({
        par_swap_rate(fixed_times, floating_times, maturities, cash_discounts, interpolate_linear),
        par_swap_rate(fixed_times, floating_times, maturities, cash_discounts, interpolate_aq),
        par_swap_rate(fixed_times, floating_times, maturities, swap_curve.discount_factors, interpolate_linear),
        par_swap_rate(fixed_times, floating_times, maturities, swap_curve.discount_factors, interpolate_aq),
    });

    const std::vector<double> cash_linear_risks = cash_risks(
        maturities,
        data.cash_rates,
        cash_discounts,
        fixed_times,
        floating_times,
        data.fixed_rate,
        linear_node_sensitivity
    );
    const std::vector<double> cash_aq_risks = cash_risks(
        maturities,
        data.cash_rates,
        cash_discounts,
        fixed_times,
        floating_times,
        data.fixed_rate,
        aq_node_sensitivity
    );
    const std::vector<double> swap_linear_risks = swap_risks(
        maturities,
        swap_curve,
        fixed_times,
        floating_times,
        data.fixed_rate,
        linear_node_sensitivity
    );
    const std::vector<double> swap_aq_risks = swap_risks(
        maturities,
        swap_curve,
        fixed_times,
        floating_times,
        data.fixed_rate,
        aq_node_sensitivity
    );

    for (std::size_t row_index = 0; row_index < maturities.size(); ++row_index) {
        rows.push_back({
            cash_linear_risks[row_index],
            cash_aq_risks[row_index],
            swap_linear_risks[row_index],
            swap_aq_risks[row_index],
        });
    }

    std::ofstream output(output_path);
    if (!output) {
        throw std::runtime_error("Could not open output file: " + output_path);
    }
    output << std::fixed << std::setprecision(8);
    for (const auto& row : rows) {
        for (std::size_t column = 0; column < row.size(); ++column) {
            if (column > 0) {
                output << ',';
            }
            output << row[column];
        }
        output << '\n';
    }
    return rows;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string input_path = argc > 1 ? argv[1] : "Input.csv";
        const std::string output_path = argc > 2 ? argv[2] : "Output.csv";
        const auto rows = solve(input_path, output_path);
        std::cout << "Wrote " << rows.size() << " rows x " << rows.front().size() << " columns to " << output_path << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
