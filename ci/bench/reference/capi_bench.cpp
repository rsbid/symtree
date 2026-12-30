// Benchmark the native CatBoost C API on the same rows as symtree.
//
// This is the implementation every Rust FFI crate wraps: `catboost-sys` exposes
// these symbols through bindgen, and `catboost-rs` / `catboost-rust` add a
// thin layer on top. Measuring the C API directly gives the latency floor and
// isolates the cost of crossing the FFI boundary from the cost of the trees.
//
// The adapter reads flat rows and splits them into float, categorical and text
// arrays using the indices reported by the model, so the same corpus drives
// float-only and mixed cases.
//
// Build (CATBOOST_INCLUDE must contain c_api.h, CATBOOST_LIB libcatboostmodel):
//   g++ -O3 -std=c++17 -I"$CATBOOST_INCLUDE" capi_bench.cpp
//       -L"$CATBOOST_LIB" -lcatboostmodel -o capi_bench
//
// Run:
//   LD_LIBRARY_PATH="$CATBOOST_LIB" ./capi_bench
//       --model ../../corpus/v1/many-trees/model.cbm
//       --rows-file ../../corpus/v1/many-trees/rows.tsv
//       --case many-trees --rows 100000 --reps 5 --depth 6
//
// Pass --hashed-cats for a categorical model to hash every category before
// timing and call CalcModelPredictionWithHashedCatFeatures. The output
// `impl` is then `catboost-cpp-hashed`, matching symtree's prepared
// Features input where hashing is outside the measured loop.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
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
    bool hashed_cats = false;
};

struct Indices {
    std::vector<std::size_t> floats;
    std::vector<std::size_t> cats;
    std::vector<std::size_t> texts;
};

struct Data {
    std::vector<std::vector<float>> floats;
    std::vector<std::vector<std::string>> cats;
    std::vector<std::vector<std::string>> texts;
};

struct Pointers {
    std::vector<const float*> floats;
    std::vector<std::vector<const char*>> cat_storage;
    std::vector<std::vector<const char*>> text_storage;
    std::vector<const char**> cats;
    std::vector<const char**> texts;
    std::vector<std::vector<int>> hashed_storage;
    std::vector<const int*> hashed_rows;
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
        } else if (option == "--hashed-cats") {
            args.hashed_cats = true;
        } else if (option == "-h" || option == "--help") {
            std::cout
                << "capi_bench --model M --rows-file R [--case NAME] [--depth D]\n"
                   "           [--rows N] [--reps N] [--warmup PERCENT] [--hashed-cats]\n";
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

std::vector<std::vector<std::string>> read_rows(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        fail("cannot open " + path);
    }
    std::vector<std::vector<std::string>> rows;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        std::vector<std::string> fields;
        if (line.empty()) {
            // An empty line is a row whose only field is an empty string; a
            // text-only model can legitimately contain one.
            fields.emplace_back();
        } else {
            std::istringstream input_line(line);
            std::string field;
            while (std::getline(input_line, field, '\t')) {
                fields.push_back(field);
            }
        }
        rows.push_back(std::move(fields));
    }
    if (rows.empty()) {
        fail("row file is empty");
    }
    const std::size_t width = rows.front().size();
    if (std::any_of(rows.begin(), rows.end(), [width](const auto& row) {
            return row.size() != width;
        })) {
        fail("row widths are not uniform");
    }
    return rows;
}

std::vector<std::vector<std::string>> materialize(
    const std::vector<std::vector<std::string>>& source,
    std::size_t rows) {
    std::vector<std::vector<std::string>> repeated;
    repeated.reserve(rows);
    for (std::size_t index = 0; index < rows; ++index) {
        repeated.push_back(source[index % source.size()]);
    }
    return repeated;
}

std::vector<std::size_t> take_indices(std::size_t* raw, std::size_t count) {
    std::vector<std::size_t> indices;
    if (count > 0 && raw != nullptr) {
        indices.assign(raw, raw + count);
    }
    std::free(raw);
    return indices;
}

void check(bool ok, const char* operation) {
    if (!ok) {
        const char* message = GetErrorString();
        fail(std::string(operation) + " failed: " + (message == nullptr ? "unknown" : message));
    }
}

Indices read_indices(ModelCalcerHandle* model) {
    Indices indices;
    std::size_t* raw = nullptr;
    std::size_t count = 0;
    check(GetFloatFeatureIndices(model, &raw, &count), "GetFloatFeatureIndices");
    indices.floats = take_indices(raw, count);
    raw = nullptr;
    count = 0;
    check(GetCatFeatureIndices(model, &raw, &count), "GetCatFeatureIndices");
    indices.cats = take_indices(raw, count);
    raw = nullptr;
    count = 0;
    check(GetTextFeatureIndices(model, &raw, &count), "GetTextFeatureIndices");
    indices.texts = take_indices(raw, count);
    return indices;
}

void check_index(std::size_t index, std::size_t width) {
    if (index >= width) {
        fail("model feature index is outside the row width");
    }
}

Data split_rows(
    const std::vector<std::vector<std::string>>& rows,
    const Indices& indices) {
    const std::size_t width = rows.front().size();
    for (const std::size_t index : indices.floats) {
        check_index(index, width);
    }
    for (const std::size_t index : indices.cats) {
        check_index(index, width);
    }
    for (const std::size_t index : indices.texts) {
        check_index(index, width);
    }

    Data data;
    data.floats.reserve(rows.size());
    data.cats.reserve(rows.size());
    data.texts.reserve(rows.size());
    for (const auto& row : rows) {
        std::vector<float> floats;
        floats.reserve(indices.floats.size());
        for (const std::size_t index : indices.floats) {
            floats.push_back(std::stof(row[index]));
        }
        std::vector<std::string> cats;
        cats.reserve(indices.cats.size());
        for (const std::size_t index : indices.cats) {
            cats.push_back(row[index]);
        }
        std::vector<std::string> texts;
        texts.reserve(indices.texts.size());
        for (const std::size_t index : indices.texts) {
            texts.push_back(row[index]);
        }
        data.floats.push_back(std::move(floats));
        data.cats.push_back(std::move(cats));
        data.texts.push_back(std::move(texts));
    }
    return data;
}

Pointers make_pointers(const Data& data, bool hashed_cats) {
    Pointers pointers;
    pointers.floats.reserve(data.floats.size());
    for (const auto& row : data.floats) {
        pointers.floats.push_back(row.data());
    }
    pointers.cat_storage.reserve(data.cats.size());
    for (const auto& row : data.cats) {
        std::vector<const char*> values;
        values.reserve(row.size());
        for (const auto& value : row) {
            values.push_back(value.c_str());
        }
        pointers.cat_storage.push_back(std::move(values));
    }
    pointers.text_storage.reserve(data.texts.size());
    for (const auto& row : data.texts) {
        std::vector<const char*> values;
        values.reserve(row.size());
        for (const auto& value : row) {
            values.push_back(value.c_str());
        }
        pointers.text_storage.push_back(std::move(values));
    }
    pointers.cats.reserve(pointers.cat_storage.size());
    for (auto& row : pointers.cat_storage) {
        pointers.cats.push_back(row.data());
    }
    pointers.texts.reserve(pointers.text_storage.size());
    for (auto& row : pointers.text_storage) {
        pointers.texts.push_back(row.data());
    }
    if (hashed_cats) {
        pointers.hashed_storage.reserve(data.cats.size());
        for (const auto& row : data.cats) {
            std::vector<int> values;
            values.reserve(row.size());
            for (const auto& value : row) {
                values.push_back(GetStringCatFeatureHash(value.data(), value.size()));
            }
            pointers.hashed_storage.push_back(std::move(values));
        }
        pointers.hashed_rows.reserve(pointers.hashed_storage.size());
        for (const auto& row : pointers.hashed_storage) {
            pointers.hashed_rows.push_back(row.data());
        }
    }
    return pointers;
}

bool call_predict(
    ModelCalcerHandle* model,
    std::size_t doc_count,
    const float** floats,
    std::size_t float_count,
    const char*** cats,
    std::size_t cat_count,
    const int** hashed_cats,
    const char*** texts,
    std::size_t text_count,
    double* result,
    std::size_t dimension) {
    const std::size_t result_size = doc_count * dimension;
    if (text_count > 0) {
        return CalcModelPredictionText(
            model,
            doc_count,
            floats,
            float_count,
            cats,
            cat_count,
            texts,
            text_count,
            result,
            result_size);
    }
    if (hashed_cats != nullptr) {
        return CalcModelPredictionWithHashedCatFeatures(
            model,
            doc_count,
            floats,
            float_count,
            hashed_cats,
            cat_count,
            result,
            result_size);
    }
    if (cat_count > 0) {
        return CalcModelPrediction(
            model, doc_count, floats, float_count, cats, cat_count, result, result_size);
    }
    return CalcModelPredictionFlat(
        model, doc_count, floats, float_count, result, result_size);
}

// Sum a prediction for the checksum. A one-value model keeps the signed sum
// used by earlier runs; a multiclass prediction sums absolute class values,
// because the classes of one row are centred around zero.
double sum_prediction(const double* values, std::size_t count, std::size_t dimension) {
    double sum = 0.0;
    for (std::size_t index = 0; index < count; ++index) {
        sum += dimension > 1 ? std::fabs(values[index]) : values[index];
    }
    return sum;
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
    if (values.empty()) {
        return 0.0;
    }
    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    const std::size_t middle = sorted.size() / 2;
    if (sorted.size() % 2 == 1) {
        return sorted[middle];
    }
    return (sorted[middle - 1] + sorted[middle]) / 2.0;
}

double minimum(const std::vector<double>& values) {
    return *std::min_element(values.begin(), values.end());
}

double maximum(const std::vector<double>& values) {
    return *std::max_element(values.begin(), values.end());
}

std::string join_samples(const std::vector<double>& values) {
    std::ostringstream joined;
    joined << std::fixed << std::setprecision(3);
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index > 0) {
            joined << ';';
        }
        joined << values[index];
    }
    return joined.str();
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);

    std::vector<double> loads;
    std::size_t trees = 0;
    for (std::size_t repetition = 0; repetition < args.reps; ++repetition) {
        const auto start = std::chrono::steady_clock::now();
        ModelCalcerHandle* handle = ModelCalcerCreate();
        check(handle != nullptr, "ModelCalcerCreate");
        check(LoadFullModelFromFile(handle, args.model.c_str()), "LoadFullModelFromFile");
        loads.push_back(milliseconds(std::chrono::steady_clock::now() - start));
        trees = GetTreeCount(handle);
        ModelCalcerDelete(handle);
    }

    ModelCalcerHandle* model = ModelCalcerCreate();
    check(model != nullptr, "ModelCalcerCreate");
    check(LoadFullModelFromFile(model, args.model.c_str()), "LoadFullModelFromFile");
    check(SetPredictionType(model, APT_RAW_FORMULA_VAL), "SetPredictionType");

    const std::size_t dimension = GetDimensionsCount(model);
    check(dimension > 0, "GetDimensionsCount");

    const Indices indices = read_indices(model);
    if (indices.floats.size() != GetFloatFeaturesCount(model)
        || indices.cats.size() != GetCatFeaturesCount(model)
        || indices.texts.size() != GetTextFeaturesCount(model)) {
        fail("feature index lists do not match the model feature counts");
    }

    const auto source = read_rows(args.rows_file);
    const auto rows = materialize(source, args.rows);
    const std::size_t width = rows.front().size();
    const auto data = split_rows(rows, indices);
    const std::size_t float_count = indices.floats.size();
    const std::size_t cat_count = indices.cats.size();
    const std::size_t text_count = indices.texts.size();
    if (args.hashed_cats && text_count > 0) {
        fail("--hashed-cats does not support text features");
    }
    const bool use_hashed = args.hashed_cats && cat_count > 0;
    auto pointers = make_pointers(data, use_hashed);

    double checksum = 0.0;
    const std::size_t warm_rows = std::max<std::size_t>(1, rows.size() * args.warmup_percent / 100);
    std::vector<double> output(rows.size() * dimension);
    std::vector<double> score(dimension);
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t row = 0; row < warm_rows; ++row) {
            check(
                call_predict(
                    model,
                    1,
                    &pointers.floats[row],
                    float_count,
                    cat_count > 0 ? &pointers.cats[row] : nullptr,
                    cat_count,
                    use_hashed ? &pointers.hashed_rows[row] : nullptr,
                    text_count > 0 ? &pointers.texts[row] : nullptr,
                    text_count,
                    score.data(),
                    dimension),
                "CalcModelPrediction single warmup");
            checksum += sum_prediction(score.data(), dimension, dimension);
        }
    }

    std::vector<double> per_row;
    per_row.reserve(args.reps);
    for (std::size_t repetition = 0; repetition < args.reps; ++repetition) {
        const auto start = std::chrono::steady_clock::now();
        double local = 0.0;
        for (std::size_t row = 0; row < rows.size(); ++row) {
            check(
                call_predict(
                    model,
                    1,
                    &pointers.floats[row],
                    float_count,
                    cat_count > 0 ? &pointers.cats[row] : nullptr,
                    cat_count,
                    use_hashed ? &pointers.hashed_rows[row] : nullptr,
                    text_count > 0 ? &pointers.texts[row] : nullptr,
                    text_count,
                    score.data(),
                    dimension),
                "CalcModelPrediction single");
            local += sum_prediction(score.data(), dimension, dimension);
        }
        per_row.push_back(
            nanoseconds_per_row(std::chrono::steady_clock::now() - start, rows.size()));
        checksum += local;
    }

    for (int pass = 0; pass < 2; ++pass) {
        check(
            call_predict(
                model,
                warm_rows,
                pointers.floats.data(),
                float_count,
                cat_count > 0 ? pointers.cats.data() : nullptr,
                cat_count,
                use_hashed ? pointers.hashed_rows.data() : nullptr,
                text_count > 0 ? pointers.texts.data() : nullptr,
                text_count,
                output.data(),
                dimension),
            "CalcModelPrediction batch warmup");
        checksum += sum_prediction(output.data(), warm_rows * dimension, dimension);
    }

    std::vector<double> batch;
    batch.reserve(args.reps);
    for (std::size_t repetition = 0; repetition < args.reps; ++repetition) {
        const auto start = std::chrono::steady_clock::now();
        check(
            call_predict(
                model,
                rows.size(),
                pointers.floats.data(),
                float_count,
                cat_count > 0 ? pointers.cats.data() : nullptr,
                cat_count,
                use_hashed ? pointers.hashed_rows.data() : nullptr,
                text_count > 0 ? pointers.texts.data() : nullptr,
                text_count,
                output.data(),
                dimension),
            "CalcModelPrediction batch");
        checksum += sum_prediction(output.data(), output.size(), dimension);
        batch.push_back(
            nanoseconds_per_row(std::chrono::steady_clock::now() - start, rows.size()));
    }

    ModelCalcerDelete(model);

    const double per_row_ns = median(per_row);
    const double batch_ns = median(batch);
    const double speedup = batch_ns > 0.0 ? per_row_ns / batch_ns : 0.0;
    const double rows_per_s = batch_ns > 0.0 ? 1e9 / batch_ns : 0.0;

    const char* implementation = args.hashed_cats ? "catboost-cpp-hashed" : "catboost-cpp";
    std::cout << std::fixed << std::setprecision(3)
              << implementation << '\t' << args.case_name << '\t' << args.depth << '\t' << trees << '\t'
              << width << '\t' << rows.size() << '\t' << median(loads) << '\t' << per_row_ns
              << '\t' << percentile(per_row, 99) << '\t' << batch_ns << '\t'
              << percentile(batch, 99) << '\t' << speedup << '\t' << rows_per_s
              << "\t-\t-\t-\t-\t" << minimum(per_row) << '\t' << maximum(per_row) << '\t'
              << join_samples(per_row) << '\t' << minimum(batch) << '\t' << maximum(batch)
              << '\t' << join_samples(batch) << '\t' << checksum << '\n';
    return 0;
}
