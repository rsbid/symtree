// Benchmark the native CatBoost C API on the same rows as symtree.
//
// This is the implementation every Rust FFI crate wraps: `catboost-sys` exposes
// these symbols through bindgen, and `catboost-rs` / `catboost-rust` add a
// thin layer on top. Measuring the C API directly gives the latency floor and
// isolates the cost of crossing the FFI boundary from the cost of the trees.
//
// Build (CATBOOST_INCLUDE must contain c_api.h, CATBOOST_LIB libcatboostmodel):
//   g++ -O3 -std=c++17 -I"$CATBOOST_INCLUDE" capi_bench.cpp \
//       -L"$CATBOOST_LIB" -lcatboostmodel -o capi_bench
//
// Run:
//   LD_LIBRARY_PATH="$CATBOOST_LIB" ./capi_bench \
//       --model ../../corpus/v1/many-trees/model.cbm \
//       --rows-file ../../corpus/v1/many-trees/rows.tsv \
//       --case many-trees --rows 100000 --reps 5 --depth 6

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "c_api.h"

namespace {

struct Args {
    std::string model;
    std::string rows_file;
    std::string case_name = "case";
    std::string depth = "-";
    std::size_t rows = 100000;
    std::size_t reps = 5;
    std::size_t warmup_percent = 10;
};

[[noreturn]] void fail(const std::string& message) {
    std::cerr << "capi_bench: " << message << '\n';
    std::exit(2);
}

std::string required_value(int argc, char** argv, int& index) {
    if (index + 1 >= argc) {
        fail("missing value for " + std::string(argv[index]));
    }
    ++index;
    return argv[index];
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "--model") {
            args.model = required_value(argc, argv, index);
        } else if (option == "--rows-file") {
            args.rows_file = required_value(argc, argv, index);
        } else if (option == "--case") {
            args.case_name = required_value(argc, argv, index);
        } else if (option == "--depth") {
            args.depth = required_value(argc, argv, index);
        } else if (option == "--rows") {
            args.rows = std::stoull(required_value(argc, argv, index));
        } else if (option == "--reps") {
            args.reps = std::stoull(required_value(argc, argv, index));
        } else if (option == "--warmup") {
            args.warmup_percent = std::stoull(required_value(argc, argv, index));
        } else if (option == "-h" || option == "--help") {
            std::cout
                << "capi_bench --model M --rows-file R [--case NAME] [--depth D]\n"
                   "           [--rows N] [--reps N] [--warmup PERCENT]\n";
            std::exit(0);
        } else {
            fail("unknown argument `" + option + "`");
        }
    }
    if (args.model.empty() || args.rows_file.empty()) {
        fail("--model and --rows-file are required");
    }
    if (args.rows == 0 || args.reps == 0 || args.warmup_percent > 90) {
        fail("--rows and --reps must be positive; --warmup is 0..=90");
    }
    return args;
}

std::vector<std::vector<float>> read_rows(const std::string& path, std::size_t features) {
    std::ifstream input(path);
    if (!input) {
        fail("cannot open " + path);
    }
    std::vector<std::vector<float>> rows;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }
        std::vector<float> row;
        std::istringstream fields(line);
        std::string field;
        while (std::getline(fields, field, '\t')) {
            row.push_back(std::stof(field));
        }
        if (row.size() != features) {
            fail("row width does not match the model feature count");
        }
        rows.push_back(std::move(row));
    }
    if (rows.empty()) {
        fail("row file is empty");
    }
    return rows;
}

double milliseconds(std::chrono::steady_clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

double nanoseconds_per_row(std::chrono::steady_clock::duration duration, std::size_t rows) {
    return std::chrono::duration<double, std::nano>(duration).count()
        / static_cast<double>(rows);
}

double percentile(std::vector<double> values, unsigned percent) {
    std::sort(values.begin(), values.end());
    const std::size_t rank = std::max<std::size_t>(
        1, (values.size() * static_cast<std::size_t>(percent) + 99) / 100);
    return values[std::min(rank, values.size()) - 1];
}

double median(const std::vector<double>& values) {
    return percentile(values, 50);
}

void check(bool ok, const char* operation) {
    if (!ok) {
        const char* message = GetErrorString();
        fail(std::string(operation) + " failed: " + (message == nullptr ? "unknown" : message));
    }
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);

    std::vector<double> loads;
    std::size_t trees = 0;
    std::size_t features = 0;
    for (std::size_t repetition = 0; repetition < args.reps; ++repetition) {
        const auto start = std::chrono::steady_clock::now();
        ModelCalcerHandle* handle = ModelCalcerCreate();
        check(handle != nullptr, "ModelCalcerCreate");
        check(LoadFullModelFromFile(handle, args.model.c_str()), "LoadFullModelFromFile");
        loads.push_back(milliseconds(std::chrono::steady_clock::now() - start));
        trees = GetTreeCount(handle);
        features = GetFloatFeaturesCount(handle);
        ModelCalcerDelete(handle);
    }

    auto rows = read_rows(args.rows_file, features);
    if (rows.size() > args.rows) {
        rows.resize(args.rows);
    }
    if (rows.size() < args.rows) {
        std::vector<std::vector<float>> repeated;
        repeated.reserve(args.rows);
        for (std::size_t index = 0; index < args.rows; ++index) {
            repeated.push_back(rows[index % rows.size()]);
        }
        rows = std::move(repeated);
    }

    ModelCalcerHandle* model = ModelCalcerCreate();
    check(model != nullptr, "ModelCalcerCreate");
    check(LoadFullModelFromFile(model, args.model.c_str()), "LoadFullModelFromFile");
    check(SetPredictionType(model, APT_RAW_FORMULA_VAL), "SetPredictionType");

    std::vector<const float*> pointers;
    pointers.reserve(rows.size());
    for (const auto& row : rows) {
        pointers.push_back(row.data());
    }
    double checksum = 0.0;
    const std::size_t warm_rows = std::max<std::size_t>(1, rows.size() * args.warmup_percent / 100);
    std::vector<double> output(rows.size());
    for (int pass = 0; pass < 2; ++pass) {
        check(CalcModelPredictionFlat(model, warm_rows, pointers.data(), features, output.data(),
                                      warm_rows),
              "CalcModelPredictionFlat warmup");
        checksum += output[0];
    }

    std::vector<double> per_row;
    per_row.reserve(args.reps);
    for (std::size_t repetition = 0; repetition < args.reps; ++repetition) {
        const auto start = std::chrono::steady_clock::now();
        double local = 0.0;
        for (const auto& row : rows) {
            const float* single[1] = {row.data()};
            double score = 0.0;
            check(CalcModelPredictionFlat(model, 1, single, features, &score, 1),
                  "CalcModelPredictionFlat single");
            local += score;
        }
        per_row.push_back(
            nanoseconds_per_row(std::chrono::steady_clock::now() - start, rows.size()));
        checksum += local;
    }

    std::vector<double> batch;
    batch.reserve(args.reps);
    for (std::size_t repetition = 0; repetition < args.reps; ++repetition) {
        const auto start = std::chrono::steady_clock::now();
        check(CalcModelPredictionFlat(model, rows.size(), pointers.data(), features, output.data(),
                                      output.size()),
              "CalcModelPredictionFlat batch");
        batch.push_back(
            nanoseconds_per_row(std::chrono::steady_clock::now() - start, rows.size()));
        double local = 0.0;
        for (const double score : output) {
            local += score;
        }
        checksum += local;
    }

    ModelCalcerDelete(model);

    const double per_row_ns = median(per_row);
    const double batch_ns = median(batch);
    const double speedup = batch_ns > 0.0 ? per_row_ns / batch_ns : 0.0;
    const double rows_per_s = batch_ns > 0.0 ? 1e9 / batch_ns : 0.0;

    std::cout << std::fixed << std::setprecision(3)
              << "catboost-cpp\t" << args.case_name << '\t' << args.depth << '\t' << trees << '\t'
              << features << '\t' << rows.size() << '\t' << median(loads) << '\t' << per_row_ns
              << '\t' << percentile(per_row, 99) << '\t' << batch_ns << '\t'
              << percentile(batch, 99) << '\t' << speedup << '\t' << rows_per_s
              << "\t-\t-\t-\t-\t" << checksum << '\n';
    return 0;
}
