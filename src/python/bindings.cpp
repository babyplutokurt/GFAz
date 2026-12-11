#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "compress/add_haplotypes_workflow.hpp"
#include "core/codec/codec.hpp"
#include "compress/compression_workflow.hpp"
#include "core/utils/debug_log.hpp"
#include "compress/decompression_workflow.hpp"
#include "compress/extraction_workflow.hpp"
#include "compress/io/gfa_parser.hpp"
#include "compress/io/gfa_writer.hpp"
#include "compress/gpu/core/gfa_graph_gpu.hpp"
#include "core/codec/serialization.hpp"
#include <iostream>
#include <stack>

#ifdef ENABLE_CUDA
#include "compress/gpu/core/codec_gpu.cuh"
#include "compress/gpu/compression/compression_workflow_gpu.hpp"
#include "compress/gpu/decompression/decompression_workflow_gpu.hpp"
#include "compress/gpu/core/serialization_gpu.hpp"
#include "compress/gpu/io/gfa_writer_gpu.hpp"

#endif

namespace py = pybind11;

namespace {
constexpr int kDefaultRounds = 8;
constexpr int kDefaultFreqThreshold = 2;
constexpr int kDefaultDeltaRound = 1;
constexpr int kDefaultNumThreads = 0;
} // namespace

gfaz::GfaGraph parse_gfa_file(const std::string &file_path,
                              bool allow_missing_segments) {
  GfaParser parser;
  parser.set_allow_missing_segments(allow_missing_segments);
  return parser.parse(file_path);
}

gfaz::CompressedData compress_gfa_with_budget(const std::string &gfa_file_path,
                                        int num_rounds, size_t freq_threshold,
                                        int delta_round, int num_threads,
                                        bool show_stats,
                                        size_t memory_budget_bytes,
                                        const std::string &tmp_dir,
                                        bool allow_missing_segments) {
  CompressOptions options;
  options.traversal_memory_budget_bytes = memory_budget_bytes;
  options.tmp_dir = tmp_dir;
  options.allow_missing_segments = allow_missing_segments;
  return compress_gfa_with_options(gfa_file_path, num_rounds, freq_threshold,
                                   delta_round, num_threads, show_stats,
                                   options);
}

std::vector<int32_t>
reconstruct_path_cpu(const std::vector<int32_t> &compressed_path,
                     const std::map<uint32_t, uint64_t> &rulebook,
                     uint32_t min_rule_id) {
  std::vector<int32_t> result;
  result.reserve(compressed_path.size() * 2);

  for (int32_t root_node : compressed_path) {
    std::stack<int32_t> stack;
    stack.push(root_node);

    while (!stack.empty()) {
      int32_t node = stack.top();
      stack.pop();
      int32_t abs_node = std::abs(node);

      if ((uint32_t)abs_node >= min_rule_id) {
        auto it = rulebook.find(abs_node);
        if (it != rulebook.end()) {
          uint64_t kmer = it->second;
          int32_t first = (int32_t)(kmer >> 32);
          int32_t second = (int32_t)(kmer & 0xFFFFFFFF);

          if (node < 0) {
            stack.push(-first);
            stack.push(-second);
          } else {
            stack.push(second);
            stack.push(first);
          }
        } else {
          result.push_back(node);
        }
      } else {
        result.push_back(node);
      }
    }
  }
  return result;
}

// Defined in path_reader_bindings.cpp.
void bind_path_reader(pybind11::module_ &m);

PYBIND11_MODULE(gfa_compression, m) {
  // Module metadata and shared defaults.
  m.doc() = "Python bindings for the GFA compression library.\n"
            "CPU and GPU workflows share the same CompressedData/.gfaz\n"
            "format. Stable APIs are exposed at the module root.\n"
            "Experimental GPU helpers are available under\n"
            "gfa_compression.experimental.gpu.";

  m.attr("DEFAULT_ROUNDS") = kDefaultRounds;
  m.attr("DEFAULT_FREQ_THRESHOLD") = kDefaultFreqThreshold;
  m.attr("DEFAULT_DELTA_ROUND") = kDefaultDeltaRound;
  m.attr("DEFAULT_NUM_THREADS") = kDefaultNumThreads;

  m.def("has_gpu_backend", []() {
#ifdef ENABLE_CUDA
    return true;
#else
    return false;
#endif
  });

  // Core data types shared by CPU and GPU workflows.
  py::class_<gfaz::WalkData>(m, "WalkData")
      .def(py::init<>())
      .def_readwrite("walks", &gfaz::WalkData::walks)
      .def_readwrite("sample_ids", &gfaz::WalkData::sample_ids)
      .def_readwrite("hap_indices", &gfaz::WalkData::hap_indices)
      .def_readwrite("seq_ids", &gfaz::WalkData::seq_ids)
      .def_readwrite("seq_starts", &gfaz::WalkData::seq_starts)
      .def_readwrite("seq_ends", &gfaz::WalkData::seq_ends);

  py::class_<WalkLookupKey>(m, "WalkLookupKey")
      .def(py::init<>())
      .def_readwrite("sample_id", &WalkLookupKey::sample_id)
      .def_readwrite("hap_index", &WalkLookupKey::hap_index)
      .def_readwrite("seq_id", &WalkLookupKey::seq_id)
      .def_readwrite("seq_start", &WalkLookupKey::seq_start)
      .def_readwrite("seq_end", &WalkLookupKey::seq_end);

  py::class_<gfaz::OptionalFieldColumn>(m, "OptionalFieldColumn")
      .def(py::init<>())
      .def_readwrite("tag", &gfaz::OptionalFieldColumn::tag)
      .def_readwrite("type", &gfaz::OptionalFieldColumn::type)
      .def_readwrite("int_values", &gfaz::OptionalFieldColumn::int_values)
      .def_readwrite("float_values", &gfaz::OptionalFieldColumn::float_values)
      .def_readwrite("char_values", &gfaz::OptionalFieldColumn::char_values)
      .def_readwrite("concatenated_strings",
                     &gfaz::OptionalFieldColumn::concatenated_strings)
      .def_readwrite("string_lengths", &gfaz::OptionalFieldColumn::string_lengths)
      .def_readwrite("b_subtypes", &gfaz::OptionalFieldColumn::b_subtypes)
      .def_readwrite("b_lengths", &gfaz::OptionalFieldColumn::b_lengths)
      .def_readwrite("b_concat_bytes", &gfaz::OptionalFieldColumn::b_concat_bytes);

  py::class_<gfaz::SegmentData>(m, "SegmentData")
      .def(py::init<>())
      .def_readwrite("node_id_to_name", &gfaz::SegmentData::node_id_to_name)
      .def_readwrite("node_sequences", &gfaz::SegmentData::node_sequences)
      .def_readwrite("optional_fields", &gfaz::SegmentData::optional_fields);

  py::class_<gfaz::PathData>(m, "PathData")
      .def(py::init<>())
      .def_readwrite("names", &gfaz::PathData::names)
      .def_readwrite("traversals", &gfaz::PathData::traversals)
      .def_readwrite("overlaps", &gfaz::PathData::overlaps);

  py::class_<gfaz::GfaGraph>(m, "GfaGraph")
      .def(py::init<>())
      .def_readonly("node_name_to_id", &gfaz::GfaGraph::node_name_to_id)
      .def_readwrite("segments", &gfaz::GfaGraph::segments)
      .def_readwrite("paths_data", &gfaz::GfaGraph::paths_data)
      .def_property(
          "node_id_to_name",
          [](gfaz::GfaGraph &graph) -> std::vector<std::string> & {
            return graph.segments.node_id_to_name;
          },
          [](gfaz::GfaGraph &graph, const std::vector<std::string> &value) {
            graph.segments.node_id_to_name = value;
          },
          py::return_value_policy::reference_internal)
      .def_property(
          "node_sequences",
          [](gfaz::GfaGraph &graph) -> std::vector<std::string> & {
            return graph.segments.node_sequences;
          },
          [](gfaz::GfaGraph &graph, const std::vector<std::string> &value) {
            graph.segments.node_sequences = value;
          },
          py::return_value_policy::reference_internal)
      .def_property(
          "segment_optional_fields",
          [](gfaz::GfaGraph &graph) -> std::vector<gfaz::OptionalFieldColumn> & {
            return graph.segments.optional_fields;
          },
          [](gfaz::GfaGraph &graph, const std::vector<gfaz::OptionalFieldColumn> &value) {
            graph.segments.optional_fields = value;
          },
          py::return_value_policy::reference_internal)
      .def_property(
          "path_names",
          [](gfaz::GfaGraph &graph) -> std::vector<std::string> & {
            return graph.paths_data.names;
          },
          [](gfaz::GfaGraph &graph, const std::vector<std::string> &value) {
            graph.paths_data.names = value;
          },
          py::return_value_policy::reference_internal)
      .def_property(
          "paths",
          [](gfaz::GfaGraph &graph) -> std::vector<std::vector<gfaz::NodeId>> & {
            return graph.paths_data.traversals;
          },
          [](gfaz::GfaGraph &graph, const std::vector<std::vector<gfaz::NodeId>> &value) {
            graph.paths_data.traversals = value;
          },
          py::return_value_policy::reference_internal)
      .def_property(
          "path_overlaps",
          [](gfaz::GfaGraph &graph) -> std::vector<std::string> & {
            return graph.paths_data.overlaps;
          },
          [](gfaz::GfaGraph &graph, const std::vector<std::string> &value) {
            graph.paths_data.overlaps = value;
          },
          py::return_value_policy::reference_internal)
      .def_readwrite("walks", &gfaz::GfaGraph::walks);

  py::class_<gfaz::LayerRuleRange>(m, "LayerRuleRange")
      .def(py::init<>())
      .def_readonly("k", &gfaz::LayerRuleRange::k)
      .def_readonly("start_id", &gfaz::LayerRuleRange::start_id)
      .def_readonly("end_id", &gfaz::LayerRuleRange::end_id)
      .def_readonly("flattened_offset", &gfaz::LayerRuleRange::flattened_offset)
      .def_readonly("element_count", &gfaz::LayerRuleRange::element_count);

  py::class_<gfaz::ZstdCompressedBlock>(m, "ZstdCompressedBlock")
      .def(py::init<>())
      .def_readonly("payload", &gfaz::ZstdCompressedBlock::payload)
      .def_readonly("original_size", &gfaz::ZstdCompressedBlock::original_size);

  py::class_<gfaz::CompressedOptionalFieldColumn>(m, "CompressedOptionalFieldColumn")
      .def(py::init<>())
      .def_readonly("tag", &gfaz::CompressedOptionalFieldColumn::tag)
      .def_readonly("type", &gfaz::CompressedOptionalFieldColumn::type)
      .def_readonly("num_elements",
                    &gfaz::CompressedOptionalFieldColumn::num_elements)
      .def_readonly("int_values_zstd",
                    &gfaz::CompressedOptionalFieldColumn::int_values_zstd)
      .def_readonly("float_values_zstd",
                    &gfaz::CompressedOptionalFieldColumn::float_values_zstd)
      .def_readonly("char_values_zstd",
                    &gfaz::CompressedOptionalFieldColumn::char_values_zstd)
      .def_readonly("strings_zstd",
                    &gfaz::CompressedOptionalFieldColumn::strings_zstd)
      .def_readonly("string_lengths_zstd",
                    &gfaz::CompressedOptionalFieldColumn::string_lengths_zstd);

  py::class_<gfaz::CompressedData>(m, "CompressedData")
      .def(py::init<>())
      .def_readonly("header_line", &gfaz::CompressedData::header_line)
      .def_readonly("layer_rule_ranges", &gfaz::CompressedData::layer_rule_ranges)
      .def_readonly("sequence_lengths", &gfaz::CompressedData::sequence_lengths)
      .def_readonly("original_path_lengths",
                    &gfaz::CompressedData::original_path_lengths)
      .def_readonly("rules_first_zstd", &gfaz::CompressedData::rules_first_zstd)
      .def_readonly("rules_second_zstd", &gfaz::CompressedData::rules_second_zstd)
      .def_readonly("paths_zstd", &gfaz::CompressedData::paths_zstd)
      .def_readonly("delta_round", &gfaz::CompressedData::delta_round)
      .def_readonly("names_zstd", &gfaz::CompressedData::names_zstd)
      .def_readonly("name_lengths_zstd", &gfaz::CompressedData::name_lengths_zstd)
      .def_readonly("overlaps_zstd", &gfaz::CompressedData::overlaps_zstd)
      .def_readonly("overlap_lengths_zstd",
                    &gfaz::CompressedData::overlap_lengths_zstd)
      .def_readonly("segment_sequences_zstd",
                    &gfaz::CompressedData::segment_sequences_zstd)
      .def_readonly("segment_seq_lengths_zstd",
                    &gfaz::CompressedData::segment_seq_lengths_zstd)
      .def_readonly("segment_optional_fields_zstd",
                    &gfaz::CompressedData::segment_optional_fields_zstd)
      .def_readonly("num_links", &gfaz::CompressedData::num_links)
      .def_readonly("link_from_ids_zstd", &gfaz::CompressedData::link_from_ids_zstd)
      .def_readonly("link_to_ids_zstd", &gfaz::CompressedData::link_to_ids_zstd)
      .def_readonly("link_from_orients_zstd",
                    &gfaz::CompressedData::link_from_orients_zstd)
      .def_readonly("link_to_orients_zstd",
                    &gfaz::CompressedData::link_to_orients_zstd)
      .def_readonly("link_overlap_nums_zstd",
                    &gfaz::CompressedData::link_overlap_nums_zstd)
      .def_readonly("link_overlap_ops_zstd",
                    &gfaz::CompressedData::link_overlap_ops_zstd)
      .def_readonly("link_optional_fields_zstd",
                    &gfaz::CompressedData::link_optional_fields_zstd)
      .def_readonly("num_jumps", &gfaz::CompressedData::num_jumps)
      .def_readonly("jump_from_ids_zstd", &gfaz::CompressedData::jump_from_ids_zstd)
      .def_readonly("jump_from_orients_zstd",
                    &gfaz::CompressedData::jump_from_orients_zstd)
      .def_readonly("jump_to_ids_zstd", &gfaz::CompressedData::jump_to_ids_zstd)
      .def_readonly("jump_to_orients_zstd",
                    &gfaz::CompressedData::jump_to_orients_zstd)
      .def_readonly("jump_distances_zstd", &gfaz::CompressedData::jump_distances_zstd)
      .def_readonly("jump_distance_lengths_zstd",
                    &gfaz::CompressedData::jump_distance_lengths_zstd)
      .def_readonly("jump_rest_fields_zstd",
                    &gfaz::CompressedData::jump_rest_fields_zstd)
      .def_readonly("jump_rest_lengths_zstd",
                    &gfaz::CompressedData::jump_rest_lengths_zstd)
      .def_readonly("num_containments", &gfaz::CompressedData::num_containments)
      .def_readonly("containment_container_ids_zstd",
                    &gfaz::CompressedData::containment_container_ids_zstd)
      .def_readonly("containment_container_orients_zstd",
                    &gfaz::CompressedData::containment_container_orients_zstd)
      .def_readonly("containment_contained_ids_zstd",
                    &gfaz::CompressedData::containment_contained_ids_zstd)
      .def_readonly("containment_contained_orients_zstd",
                    &gfaz::CompressedData::containment_contained_orients_zstd)
      .def_readonly("containment_positions_zstd",
                    &gfaz::CompressedData::containment_positions_zstd)
      .def_readonly("containment_overlaps_zstd",
                    &gfaz::CompressedData::containment_overlaps_zstd)
      .def_readonly("containment_overlap_lengths_zstd",
                    &gfaz::CompressedData::containment_overlap_lengths_zstd)
      .def_readonly("containment_rest_fields_zstd",
                    &gfaz::CompressedData::containment_rest_fields_zstd)
      .def_readonly("containment_rest_lengths_zstd",
                    &gfaz::CompressedData::containment_rest_lengths_zstd)
      .def_readonly("walk_lengths", &gfaz::CompressedData::walk_lengths)
      .def_readonly("original_walk_lengths",
                    &gfaz::CompressedData::original_walk_lengths)
      .def_readonly("walks_zstd", &gfaz::CompressedData::walks_zstd)
      .def_readonly("walk_sample_ids_zstd",
                    &gfaz::CompressedData::walk_sample_ids_zstd)
      .def_readonly("walk_sample_id_lengths_zstd",
                    &gfaz::CompressedData::walk_sample_id_lengths_zstd)
      .def_readonly("walk_hap_indices_zstd",
                    &gfaz::CompressedData::walk_hap_indices_zstd)
      .def_readonly("walk_seq_ids_zstd", &gfaz::CompressedData::walk_seq_ids_zstd)
      .def_readonly("walk_seq_id_lengths_zstd",
                    &gfaz::CompressedData::walk_seq_id_lengths_zstd)
      .def_readonly("walk_seq_starts_zstd",
                    &gfaz::CompressedData::walk_seq_starts_zstd)
      .def_readonly("walk_seq_ends_zstd", &gfaz::CompressedData::walk_seq_ends_zstd);

  // Stable CPU-oriented APIs at module root.
  m.def("compress", &compress_gfa_with_budget,
        "Compress a GFA file (returns CompressedData). A non-zero "
        "memory_budget_bytes caps the path/walk data held in memory and "
        "streams the rest through a temp file in tmp_dir; the result is "
        "identical. A record that references an undefined segment is an "
        "error unless allow_missing_segments is set, which drops it.",
        py::arg("gfa_file_path"), py::arg("num_rounds") = kDefaultRounds,
        py::arg("freq_threshold") = kDefaultFreqThreshold,
        py::arg("delta_round") = kDefaultDeltaRound,
        py::arg("num_threads") = kDefaultNumThreads,
        py::arg("show_stats") = false, py::arg("memory_budget_bytes") = 0,
        py::arg("tmp_dir") = "", py::arg("allow_missing_segments") = false);

  m.def(
      "decompress",
      [](const gfaz::CompressedData &data, int num_threads) {
        gfaz::GfaGraph graph;
        decompress_gfa(data, graph, num_threads);
        return graph;
      },
      "Decompress CompressedData to GfaGraph", py::arg("data"),
      py::arg("num_threads") = kDefaultNumThreads);

  m.def(
      "verify_round_trip",
      [](const gfaz::GfaGraph &original, const gfaz::GfaGraph &decompressed) {
        // Verify header
        if (original.header_line != decompressed.header_line) {
          std::cerr << "Verification Failed: Header mismatch. Original: '"
                    << original.header_line << "', Decompressed: '"
                    << decompressed.header_line << "'" << std::endl;
          return false;
        }

        if (original.paths_data.traversals.size() != decompressed.paths_data.traversals.size()) {
          std::cerr << "Verification Failed: Path count mismatch. Original: "
                    << original.paths_data.traversals.size()
                    << ", Decompressed: " << decompressed.paths_data.traversals.size()
                    << std::endl;
          return false;
        }

        // Bounds check for path_names and path_overlaps
        if (original.paths_data.names.size() != original.paths_data.traversals.size() ||
            decompressed.paths_data.names.size() != decompressed.paths_data.traversals.size()) {
          std::cerr
              << "Verification Failed: path_names size mismatch with paths."
              << std::endl;
          return false;
        }
        if (original.paths_data.overlaps.size() != original.paths_data.traversals.size() ||
            decompressed.paths_data.overlaps.size() != decompressed.paths_data.traversals.size()) {
          std::cerr
              << "Verification Failed: path_overlaps size mismatch with paths."
              << std::endl;
          return false;
        }

        for (size_t i = 0; i < original.paths_data.traversals.size(); ++i) {
          const std::vector<gfaz::NodeId> &original_path = original.paths_data.traversals[i];
          const std::vector<gfaz::NodeId> &decompressed_path = decompressed.paths_data.traversals[i];

          if (original_path.size() != decompressed_path.size()) {
            std::cerr << "Verification Failed: Path index " << i
                      << " length mismatch. Original: " << original_path.size()
                      << ", Decomp: " << decompressed_path.size() << std::endl;
            return false;
          }

          for (size_t j = 0; j < original_path.size(); ++j) {
            if (original_path[j] != decompressed_path[j]) {
              std::cerr << "Verification Failed: Path index " << i
                        << " element " << j << " mismatch." << std::endl;
              return false;
            }
          }

          // Check Overlap
          if (original.paths_data.overlaps[i] != decompressed.paths_data.overlaps[i]) {
            std::cerr << "Verification Failed: Path index " << i
                      << " overlap mismatch." << std::endl;
            return false;
          }

          // Check Name
          if (original.paths_data.names[i] != decompressed.paths_data.names[i]) {
            std::cerr << "Verification Failed: Path index " << i
                      << " name mismatch." << std::endl;
            return false;
          }
        }

        // Verify Segments (Sequences)
        // IDs are 1-based, index 0 is placeholder
        if (original.segments.node_sequences.size() !=
            decompressed.segments.node_sequences.size()) {
          std::cerr
              << "Verification Failed: Node sequence count mismatch. Original: "
              << original.segments.node_sequences.size()
              << ", Decompressed: " << decompressed.segments.node_sequences.size()
              << std::endl;
          return false;
        }

        for (size_t i = 1; i < original.segments.node_sequences.size(); ++i) {
          const std::string &orig_seq = original.segments.node_sequences[i];
          const std::string &dec_seq = decompressed.segments.node_sequences[i];

          if (orig_seq != dec_seq) {
            // Try to report ID. Since we assume ID = index, we can say Node ID
            // i.
            std::cerr << "Verification Failed: Sequence mismatch for Node ID "
                      << i << ". Original: "
                      << orig_seq.substr(0,
                                         std::min<size_t>(20, orig_seq.size()))
                      << "..."
                      << ", Decompressed: "
                      << dec_seq.substr(0, std::min<size_t>(20, dec_seq.size()))
                      << "..." << std::endl;
            return false;
          }
        }

        // Verify Links
        if (original.links.from_ids.size() !=
            decompressed.links.from_ids.size()) {
          std::cerr << "Verification Failed: Link count mismatch. Original: "
                    << original.links.from_ids.size()
                    << ", Decompressed: " << decompressed.links.from_ids.size()
                    << std::endl;
          return false;
        }

        for (size_t i = 0; i < original.links.from_ids.size(); ++i) {
          if (original.links.from_ids[i] != decompressed.links.from_ids[i] ||
              original.links.to_ids[i] != decompressed.links.to_ids[i] ||
              original.links.from_orients[i] !=
                  decompressed.links.from_orients[i] ||
              original.links.to_orients[i] !=
                  decompressed.links.to_orients[i] ||
              original.links.overlap_nums[i] !=
                  decompressed.links.overlap_nums[i] ||
              original.links.overlap_ops[i] !=
                  decompressed.links.overlap_ops[i]) {
            std::cerr << "Verification Failed: Link index " << i << " mismatch."
                      << std::endl;
            return false;
          }
        }

        // Verify Segment Optional Fields
        if (original.segments.optional_fields.size() !=
            decompressed.segments.optional_fields.size()) {
          std::cerr << "Verification Failed: Segment optional field column "
                       "count mismatch. Original: "
                    << original.segments.optional_fields.size()
                    << ", Decompressed: "
                    << decompressed.segments.optional_fields.size() << std::endl;
          return false;
        }

        for (size_t col = 0; col < original.segments.optional_fields.size();
             ++col) {
          const auto &orig_col = original.segments.optional_fields[col];
          const auto &dec_col = decompressed.segments.optional_fields[col];

          if (orig_col.tag != dec_col.tag || orig_col.type != dec_col.type) {
            std::cerr << "Verification Failed: Segment optional field column "
                      << col << " tag/type mismatch." << std::endl;
            return false;
          }

          // Check values based on type
          if (orig_col.int_values != dec_col.int_values ||
              orig_col.float_values != dec_col.float_values ||
              orig_col.char_values != dec_col.char_values ||
              orig_col.concatenated_strings != dec_col.concatenated_strings ||
              orig_col.string_lengths != dec_col.string_lengths ||
              orig_col.b_subtypes != dec_col.b_subtypes ||
              orig_col.b_lengths != dec_col.b_lengths ||
              orig_col.b_concat_bytes != dec_col.b_concat_bytes) {
            std::cerr << "Verification Failed: Segment optional field column "
                      << col << " (tag=" << orig_col.tag << ") values mismatch."
                      << std::endl;
            return false;
          }
        }

        // Verify Link Optional Fields
        if (original.link_optional_fields.size() !=
            decompressed.link_optional_fields.size()) {
          std::cerr << "Verification Failed: Link optional field column count "
                       "mismatch. Original: "
                    << original.link_optional_fields.size()
                    << ", Decompressed: "
                    << decompressed.link_optional_fields.size() << std::endl;
          return false;
        }

        for (size_t col = 0; col < original.link_optional_fields.size();
             ++col) {
          const auto &orig_col = original.link_optional_fields[col];
          const auto &dec_col = decompressed.link_optional_fields[col];

          if (orig_col.tag != dec_col.tag || orig_col.type != dec_col.type) {
            std::cerr << "Verification Failed: Link optional field column "
                      << col << " tag/type mismatch." << std::endl;
            return false;
          }

          if (orig_col.int_values != dec_col.int_values ||
              orig_col.float_values != dec_col.float_values ||
              orig_col.char_values != dec_col.char_values ||
              orig_col.concatenated_strings != dec_col.concatenated_strings ||
              orig_col.string_lengths != dec_col.string_lengths ||
              orig_col.b_subtypes != dec_col.b_subtypes ||
              orig_col.b_lengths != dec_col.b_lengths ||
              orig_col.b_concat_bytes != dec_col.b_concat_bytes) {
            std::cerr << "Verification Failed: Link optional field column "
                      << col << " (tag=" << orig_col.tag << ") values mismatch."
                      << std::endl;
            return false;
          }
        }

        // Verify J-lines (jumps)
        if (original.jumps.size() != decompressed.jumps.size()) {
          std::cerr << "Verification Failed: J-lines count mismatch. Original: "
                    << original.jumps.size()
                    << ", Decompressed: " << decompressed.jumps.size()
                    << std::endl;
          return false;
        }
        if (original.jumps.from_ids != decompressed.jumps.from_ids ||
            original.jumps.to_ids != decompressed.jumps.to_ids ||
            original.jumps.from_orients != decompressed.jumps.from_orients ||
            original.jumps.to_orients != decompressed.jumps.to_orients ||
            original.jumps.distances != decompressed.jumps.distances) {
          std::cerr << "Verification Failed: J-lines content mismatch."
                    << std::endl;
          return false;
        }

        // Verify C-lines (containments)
        if (original.containments.size() != decompressed.containments.size()) {
          std::cerr << "Verification Failed: C-lines count mismatch. Original: "
                    << original.containments.size()
                    << ", Decompressed: " << decompressed.containments.size()
                    << std::endl;
          return false;
        }
        if (original.containments.container_ids !=
                decompressed.containments.container_ids ||
            original.containments.contained_ids !=
                decompressed.containments.contained_ids ||
            original.containments.container_orients !=
                decompressed.containments.container_orients ||
            original.containments.contained_orients !=
                decompressed.containments.contained_orients ||
            original.containments.positions !=
                decompressed.containments.positions ||
            original.containments.overlaps !=
                decompressed.containments.overlaps) {
          std::cerr << "Verification Failed: C-lines content mismatch."
                    << std::endl;
          return false;
        }

        // Verify W-lines (Walks)
        if (original.walks.walks.size() != decompressed.walks.walks.size()) {
          std::cerr << "Verification Failed: Walk count mismatch. Original: "
                    << original.walks.walks.size()
                    << ", Decompressed: " << decompressed.walks.walks.size()
                    << std::endl;
          return false;
        }

        for (size_t w = 0; w < original.walks.walks.size(); ++w) {
          // Check walk sequence
          if (original.walks.walks[w] != decompressed.walks.walks[w]) {
            std::cerr << "Verification Failed: Walk " << w
                      << " sequence mismatch. "
                      << "Original size: " << original.walks.walks[w].size()
                      << ", Decompressed size: "
                      << decompressed.walks.walks[w].size() << std::endl;
            return false;
          }

          // Check walk metadata
          if (w < original.walks.sample_ids.size() &&
              w < decompressed.walks.sample_ids.size() &&
              original.walks.sample_ids[w] !=
                  decompressed.walks.sample_ids[w]) {
            std::cerr << "Verification Failed: Walk " << w
                      << " sample_id mismatch." << std::endl;
            return false;
          }

          if (w < original.walks.hap_indices.size() &&
              w < decompressed.walks.hap_indices.size() &&
              original.walks.hap_indices[w] !=
                  decompressed.walks.hap_indices[w]) {
            std::cerr << "Verification Failed: Walk " << w
                      << " hap_index mismatch." << std::endl;
            return false;
          }

          if (w < original.walks.seq_ids.size() &&
              w < decompressed.walks.seq_ids.size() &&
              original.walks.seq_ids[w] != decompressed.walks.seq_ids[w]) {
            std::cerr << "Verification Failed: Walk " << w
                      << " seq_id mismatch." << std::endl;
            return false;
          }

          if (w < original.walks.seq_starts.size() &&
              w < decompressed.walks.seq_starts.size() &&
              original.walks.seq_starts[w] !=
                  decompressed.walks.seq_starts[w]) {
            std::cerr << "Verification Failed: Walk " << w
                      << " seq_start mismatch." << std::endl;
            return false;
          }

          if (w < original.walks.seq_ends.size() &&
              w < decompressed.walks.seq_ends.size() &&
              original.walks.seq_ends[w] != decompressed.walks.seq_ends[w]) {
            std::cerr << "Verification Failed: Walk " << w
                      << " seq_end mismatch." << std::endl;
            return false;
          }
        }

        GFAZ_LOG("Verification Successful: All fields match.");
        return true;
      },
      "Verify round-trip correctness", py::arg("original"),
      py::arg("decompressed"));
  m.attr("verify_roundtrip") = m.attr("verify_round_trip");

  // Stable naming-normalized aliases.
  m.def("parse", &parse_gfa_file, "Parse a GFA file",
        py::arg("file_path"), py::arg("allow_missing_segments") = false);
  m.def("parse_gfa", &parse_gfa_file, "Parse a GFA file",
        py::arg("file_path"), py::arg("allow_missing_segments") = false);
  m.def("compress_file", &compress_gfa_with_budget,
        "Alias for compress with normalized argument names",
        py::arg("gfa_file_path"), py::arg("rounds") = kDefaultRounds,
        py::arg("threshold") = kDefaultFreqThreshold,
        py::arg("delta_round") = kDefaultDeltaRound,
        py::arg("threads") = kDefaultNumThreads,
        py::arg("show_stats") = false, py::arg("memory_budget_bytes") = 0,
        py::arg("tmp_dir") = "", py::arg("allow_missing_segments") = false);
  m.def(
      "decompress_data",
      [](const gfaz::CompressedData &data, int threads) {
        gfaz::GfaGraph graph;
        decompress_gfa(data, graph, threads);
        return graph;
      },
      "Alias for decompress with normalized argument names", py::arg("data"),
      py::arg("threads") = kDefaultNumThreads);

  m.def("serialize", &gfaz::serialize_compressed_data,
        "Serialize CompressedData to the shared .gfaz binary format",
        py::arg("data"), py::arg("output_path"));
  m.def("serialize_file", &gfaz::serialize_compressed_data,
        "Serialize CompressedData to the shared .gfaz binary format",
        py::arg("data"), py::arg("output_path"));

  m.def("deserialize",
        py::overload_cast<const std::string &>(
            &gfaz::deserialize_compressed_data),
        "Deserialize CompressedData from the shared .gfaz binary format",
        py::arg("input_path"));
  m.def("deserialize_file",
        py::overload_cast<const std::string &>(
            &gfaz::deserialize_compressed_data),
        "Deserialize CompressedData from the shared .gfaz binary format",
        py::arg("input_path"));

#ifdef ENABLE_CUDA
  m.def("serialize_gpu", &serialize_compressed_data_gpu,
        "Compatibility alias for serialize(); writes the shared .gfaz format",
        py::arg("data"), py::arg("output_path"));

  m.def("deserialize_gpu", &deserialize_compressed_data_gpu,
        "Compatibility alias for deserialize(); reads the shared .gfaz format",
        py::arg("input_path"));
#endif

  m.def("write_gfa", &write_gfa, "Write GfaGraph to GFA file", py::arg("graph"),
        py::arg("output_path"));
  m.def("write_gfa_from_compressed_data",
        static_cast<void (*)(const gfaz::CompressedData &, const std::string &,
                             int)>(&write_gfa_from_compressed_data),
        "Write GFA directly from CompressedData without materializing full "
        "path/walk vectors",
        py::arg("data"), py::arg("output_path"),
        py::arg("num_threads") = kDefaultNumThreads);
  m.def("extract_path_line", &extract_path_line_by_name,
        "Extract a single P-line from CompressedData", py::arg("data"),
        py::arg("path_name"), py::arg("num_threads") = kDefaultNumThreads);
  m.def("extract_path_lines", &extract_path_lines_by_name,
        "Extract multiple P-lines from CompressedData", py::arg("data"),
        py::arg("path_names"), py::arg("num_threads") = kDefaultNumThreads);
  m.def("extract_walk_line", &extract_walk_line,
        "Extract a single W-line from CompressedData", py::arg("data"),
        py::arg("sample_id"), py::arg("hap_index"), py::arg("seq_id"),
        py::arg("seq_start"), py::arg("seq_end"),
        py::arg("num_threads") = kDefaultNumThreads);
  m.def("extract_walk_line_by_name", &extract_walk_line_by_name,
        "Extract a single W-line from CompressedData using walk name",
        py::arg("data"), py::arg("walk_name"),
        py::arg("num_threads") = kDefaultNumThreads);
  m.def("extract_walk_lines", &extract_walk_lines,
        "Extract multiple W-lines from CompressedData using full walk "
        "identifiers",
        py::arg("data"), py::arg("walk_keys"),
        py::arg("num_threads") = kDefaultNumThreads);
  m.def("extract_walk_lines_by_name", &extract_walk_lines_by_name,
        "Extract multiple W-lines from CompressedData using walk names",
        py::arg("data"), py::arg("walk_names"),
        py::arg("num_threads") = kDefaultNumThreads);
  m.def(
      "add_haplotypes",
      [](gfaz::CompressedData data, const std::string &haplotypes_path, int threads) {
        add_haplotypes(data, haplotypes_path, threads);
        return data;
      },
      "Append path-only or walk-only haplotypes to CompressedData using the "
      "existing rulebook",
      py::arg("data"), py::arg("haplotypes_path"),
      py::arg("threads") = kDefaultNumThreads);

  // CPU helper utilities.
  m.def("cpu_reconstruct_path", &reconstruct_path_cpu,
        "Reconstruct path on CPU", py::arg("compressed_path"),
        py::arg("rulebook"), py::arg("min_rule_id"));

  py::class_<FlattenedStrings>(m, "FlattenedStrings")
      .def(py::init<>())
      .def_readonly("data", &FlattenedStrings::data)
      .def_readonly("lengths", &FlattenedStrings::lengths)
      .def("count", &FlattenedStrings::count)
      .def("total_chars", &FlattenedStrings::total_chars);

  py::class_<FlattenedPaths>(m, "FlattenedPaths")
      .def(py::init<>())
      .def_readonly("data", &FlattenedPaths::data)
      .def_readonly("lengths", &FlattenedPaths::lengths)
      .def("num_paths", &FlattenedPaths::num_paths)
      .def("total_nodes", &FlattenedPaths::total_nodes);

  // GPU-friendly graph/view data types available at module root. The backing
  // definitions live in the CUDA-only sources, so these stay behind the guard;
  // CPU-only builds would otherwise load with an undefined symbol.
#ifdef ENABLE_CUDA
  py::class_<GfaGraph_gpu>(m, "GfaGraph_gpu")
      .def(py::init<>())
      .def_readonly("header_line", &GfaGraph_gpu::header_line)
      .def_readonly("num_segments", &GfaGraph_gpu::num_segments)
      .def_readonly("num_paths", &GfaGraph_gpu::num_paths)
      .def_readonly("num_walks", &GfaGraph_gpu::num_walks)
      .def_readonly("num_links", &GfaGraph_gpu::num_links)
      .def_readonly("node_names", &GfaGraph_gpu::node_names)
      .def_readonly("node_sequences", &GfaGraph_gpu::node_sequences)
      .def_readonly("paths", &GfaGraph_gpu::paths)
      .def_readonly("path_names", &GfaGraph_gpu::path_names)
      .def_readonly("path_overlaps", &GfaGraph_gpu::path_overlaps)
      .def_readonly("walk_sample_ids", &GfaGraph_gpu::walk_sample_ids)
      .def_readonly("walk_hap_indices", &GfaGraph_gpu::walk_hap_indices)
      .def_readonly("walk_seq_ids", &GfaGraph_gpu::walk_seq_ids)
      .def_readonly("walk_seq_starts", &GfaGraph_gpu::walk_seq_starts)
      .def_readonly("walk_seq_ends", &GfaGraph_gpu::walk_seq_ends)
      .def_readonly("link_from_ids", &GfaGraph_gpu::link_from_ids)
      .def_readonly("link_to_ids", &GfaGraph_gpu::link_to_ids)
      .def_readonly("jump_from_ids", &GfaGraph_gpu::jump_from_ids)
      .def_readonly("jump_to_ids", &GfaGraph_gpu::jump_to_ids)
      .def_readonly("containment_container_ids",
                    &GfaGraph_gpu::containment_container_ids)
      .def_readonly("containment_contained_ids",
                    &GfaGraph_gpu::containment_contained_ids)
      .def("paths_total_elements", &GfaGraph_gpu::paths_total_elements)
      .def("segments_total_chars", &GfaGraph_gpu::segments_total_chars)
      .def("num_jumps", &GfaGraph_gpu::num_jumps)
      .def("num_containments", &GfaGraph_gpu::num_containments);

  // Stable high-level GPU layout conversion helpers.
  m.def("convert_to_gpu_layout", &convert_to_gpu_layout,
        "Convert GfaGraph to GPU-friendly layout", py::arg("graph"));

  m.def("convert_from_gpu_layout", &convert_from_gpu_layout,
        "Convert GfaGraph_gpu back to GfaGraph", py::arg("gpu_graph"));
#endif

  py::module_ experimental =
      m.def_submodule("experimental", "Experimental or low-level APIs.");

#ifdef ENABLE_CUDA
  py::module_ experimental_gpu = experimental.def_submodule(
      "gpu", "Experimental low-level GPU helper APIs.");

  // Experimental low-level GPU codec/rule-table helpers.
  experimental_gpu.def("delta_encode_paths", &gpu_codec::delta_encode_paths,
                       "Delta encode flattened paths on GPU using CUB "
                       "(in-place)",
                       py::arg("paths"));

  experimental_gpu.def("delta_decode_paths", &gpu_codec::delta_decode_paths,
                       "Delta decode flattened paths on GPU using CUB "
                       "(in-place)",
                       py::arg("paths"));

  experimental_gpu.def("find_max_abs_node", &gpu_codec::find_max_abs_node,
                       "Find maximum absolute node ID in flattened paths on "
                       "GPU",
                       py::arg("paths"));

  experimental_gpu.def("find_repeated_2mers", &gpu_codec::find_repeated_2mers,
                       "Find 2-mers that appear >= 2 times in the paths using "
                       "GPU",
                       py::arg("paths"));

  // Expose opaque GPU rule-table pointer as an integer handle.
  experimental_gpu.def(
      "create_rule_table",
      [](const std::vector<uint64_t> &rules, uint32_t start_id) -> size_t {
        void *ptr = gpu_codec::create_rule_table_gpu(rules, start_id);
        return reinterpret_cast<size_t>(ptr);
      },
      "Create GPU Rule Hash Table");

  experimental_gpu.def(
      "apply_2mer_rules",
      [](GfaGraph_gpu &graph, size_t table_ptr, uint32_t num_rules,
         uint32_t start_id) {
        void *ptr = reinterpret_cast<void *>(table_ptr);
        std::vector<uint8_t> rules_used(num_rules, 0);
        gpu_codec::apply_2mer_rules_gpu(graph.paths, ptr, rules_used,
                                        start_id);
        return rules_used;
      },
      "Apply 2-mer rules on GPU (modifies graph.paths). Returns rules_used "
      "vector.",
      py::arg("graph"), py::arg("table_ptr"), py::arg("num_rules"),
      py::arg("start_id"));

  experimental_gpu.def(
      "compact_rules_and_remap", &gpu_codec::compact_rules_and_remap_gpu,
      "Compact rules and remap path IDs on GPU", py::arg("paths"),
      py::arg("rules_used"), py::arg("current_rules"), py::arg("start_id"));

  experimental_gpu.def(
      "sort_rules_and_remap", &gpu_codec::sort_rules_and_remap_gpu,
      "Sort rules by value (for delta efficiency) and remap "
      "path IDs on GPU",
      py::arg("paths"), py::arg("current_rules"), py::arg("start_id"));

  experimental_gpu.def(
      "free_rule_table",
      [](size_t table_ptr) {
        void *ptr = reinterpret_cast<void *>(table_ptr);
        gpu_codec::free_rule_table_gpu(ptr);
      },
      "Free GPU Rule Hash Table");

  experimental_gpu.def(
      "run_compression_2mer",
      [](FlattenedPaths &paths, uint32_t next_starting_id, int num_rounds) {
        // We need to return the updated next_starting_id and the
        // master_rulebook
        std::map<uint32_t, uint64_t> master_rulebook;

        gpu_codec::run_compression_layer_2mer_gpu(paths, next_starting_id,
                                                  num_rounds, master_rulebook);

        return py::make_tuple(next_starting_id, master_rulebook);
      },
      "Run full 2-mer compression layer on GPU", py::arg("paths"),
      py::arg("next_starting_id"), py::arg("num_rounds") = kDefaultRounds);

  experimental_gpu.def(
      "run_compression_2mer_device",
      [](FlattenedPaths &paths, uint32_t next_starting_id, int num_rounds) {
        std::map<uint32_t, uint64_t> master_rulebook;

        gpu_codec::FlattenedPathsDevice device_paths =
            gpu_codec::copy_paths_to_device(paths);
        gpu_codec::run_compression_layer_2mer_gpu_device(
            device_paths, next_starting_id, num_rounds, master_rulebook);
        gpu_codec::copy_paths_to_host(device_paths, paths);

        return py::make_tuple(next_starting_id, master_rulebook);
      },
      "Run full 2-mer compression layer on GPU using device-side paths",
      py::arg("paths"), py::arg("next_starting_id"),
      py::arg("num_rounds") = kDefaultRounds);

  // GPU-resident compressed formats, options, and path-compression helpers.

  py::class_<gpu_compression::GpuCompressionOptions>(m, "GpuCompressionOptions")
      .def(py::init<>())
      .def_readwrite(
          "rolling_input_chunk_bytes",
          &gpu_compression::GpuCompressionOptions::rolling_input_chunk_bytes)
      .def_readwrite("num_threads",
                     &gpu_compression::GpuCompressionOptions::num_threads)
      .def_property(
          "rolling_chunk_bytes",
          [](gpu_compression::GpuCompressionOptions &options) {
            return options.rolling_input_chunk_bytes;
          },
          [](gpu_compression::GpuCompressionOptions &options, size_t value) {
            options.rolling_input_chunk_bytes = value;
          })
      .def_readwrite(
          "force_rolling_scheduler",
          &gpu_compression::GpuCompressionOptions::force_rolling_scheduler)
      .def_readwrite(
          "force_full_device_legacy",
          &gpu_compression::GpuCompressionOptions::force_full_device_legacy);

  py::class_<gpu_decompression::GpuDecompressionOptions>(
      m, "GpuDecompressionOptions")
      .def(py::init<>())
      .def_readwrite(
          "traversals_per_chunk",
          &gpu_decompression::GpuDecompressionOptions::traversals_per_chunk)
      .def_readwrite("rolling_output_chunk_bytes",
                     &gpu_decompression::GpuDecompressionOptions::
                         rolling_output_chunk_bytes)
      .def_property(
          "max_expanded_chunk_bytes",
          [](gpu_decompression::GpuDecompressionOptions &options) {
            return options.rolling_output_chunk_bytes;
          },
          [](gpu_decompression::GpuDecompressionOptions &options,
             size_t value) {
            options.rolling_output_chunk_bytes = value;
          })
      .def_readwrite("use_legacy_full_decompression",
                     &gpu_decompression::GpuDecompressionOptions::
                         use_legacy_full_decompression);

  experimental_gpu.def(
      "run_path_compression",
      [](const FlattenedPaths &paths, uint32_t num_paths, int num_rounds) {
        return gpu_compression::run_path_compression_gpu(paths, num_paths,
                                                         num_rounds);
      },
      "GPU-resident path compression returning the shared CompressedData "
      "format.",
      py::arg("paths"), py::arg("num_paths"),
      py::arg("num_rounds") = kDefaultRounds);

  // Stable high-level GPU compression/decompression APIs at module root.
  m.def(
      "compress_gfa_gpu",
      [](const std::string &gfa_file_path, int num_rounds,
         gpu_compression::GpuCompressionOptions options) {
        return gpu_compression::compress_gfa_gpu(gfa_file_path, num_rounds,
                                                 options);
      },
      "Parse GFA and run GPU path compression with path metadata compression.\n"
      "Returns the shared CompressedData representation used by both "
      "backends.\n"
      "Rules are stored as delta-encoded Zstd-compressed first/second "
      "element arrays.",
      py::arg("gfa_file_path"), py::arg("num_rounds") = kDefaultRounds,
      py::arg("options") = gpu_compression::GpuCompressionOptions{});

  m.def(
      "compress_gpu_graph",
      [](const GfaGraph_gpu &gpu_graph, int num_rounds,
         gpu_compression::GpuCompressionOptions options) {
        return gpu_compression::compress_gpu_graph(gpu_graph, num_rounds,
                                                   options);
      },
      "GPU compression from pre-converted GfaGraph_gpu.\n"
      "Returns the same CompressedData format as CPU compression.\n"
      "Use this for accurate timing of compression-only (no parsing).",
      py::arg("gpu_graph"), py::arg("num_rounds") = kDefaultRounds,
      py::arg("options") = gpu_compression::GpuCompressionOptions{});

  // Experimental convenience helpers built on compressed GPU payloads.
  experimental_gpu.def(
      "build_rulebook",
      [](const gfaz::CompressedData &data) {
        return gpu_compression::build_rulebook(data);
      },
      "Build rulebook map from CompressedData.\n"
      "Decompresses and inverse delta-encodes the rules.\n"
      "Returns dict mapping rule_id -> packed_2mer (uint64).",
      py::arg("data"));

  experimental_gpu.def(
      "decompress_encoded_path",
      [](const gfaz::ZstdCompressedBlock &block) {
        return gfaz::Codec::zstd_decompress_int32_vector(block);
      },
      "Decompress an encoded path block to vector<int32>.", py::arg("block"));

  experimental_gpu.def(
      "get_min_rule_id",
      [](const std::vector<gfaz::LayerRuleRange> &layer_ranges) {
        if (layer_ranges.empty()) {
          return (uint32_t)0;
        }
        return layer_ranges[0].start_id;
      },
      "Get minimum rule ID from layer ranges.", py::arg("layer_ranges"));

  experimental_gpu.def(
      "decompress_path_lengths",
      [](const std::vector<uint32_t> &lengths) { return lengths; },
      "Return stored path lengths.", py::arg("lengths"));

  experimental_gpu.def(
      "decompress_paths_gpu",
      [](const gfaz::CompressedData &data) {
        return gpu_decompression::decompress_paths_gpu(data);
      },
      "GPU-accelerated path decompression.\n"
      "Decompresses shared Zstd blocks, inverse delta-encodes rules, and "
      "expands paths on GPU.\n"
      "Returns FlattenedPaths with decompressed data and lengths.",
      py::arg("data"));

  // Backward-compatible aliases for legacy flat module names.
  m.attr("gpu_delta_encode_paths") =
      experimental_gpu.attr("delta_encode_paths");
  m.attr("gpu_delta_decode_paths") =
      experimental_gpu.attr("delta_decode_paths");
  m.attr("gpu_find_max_abs_node") = experimental_gpu.attr("find_max_abs_node");
  m.attr("gpu_find_repeated_2mers") =
      experimental_gpu.attr("find_repeated_2mers");
  m.attr("gpu_create_rule_table") = experimental_gpu.attr("create_rule_table");
  m.attr("gpu_apply_2mer_rules") = experimental_gpu.attr("apply_2mer_rules");
  m.attr("gpu_compact_rules_and_remap") =
      experimental_gpu.attr("compact_rules_and_remap");
  m.attr("gpu_sort_rules_and_remap") =
      experimental_gpu.attr("sort_rules_and_remap");
  m.attr("gpu_free_rule_table") = experimental_gpu.attr("free_rule_table");
  m.attr("gpu_run_compression_2mer") =
      experimental_gpu.attr("run_compression_2mer");
  m.attr("gpu_run_compression_2mer_device") =
      experimental_gpu.attr("run_compression_2mer_device");
  m.attr("gpu_run_path_compression") =
      experimental_gpu.attr("run_path_compression");
  m.attr("build_rulebook") = experimental_gpu.attr("build_rulebook");
  m.attr("get_min_rule_id") = experimental_gpu.attr("get_min_rule_id");
  m.attr("decompress_encoded_path") =
      experimental_gpu.attr("decompress_encoded_path");
  m.attr("decompress_path_lengths") =
      experimental_gpu.attr("decompress_path_lengths");
  m.attr("decompress_paths_gpu") =
      experimental_gpu.attr("decompress_paths_gpu");

  m.def(
      "decompress_to_gpu_layout",
      [](const gfaz::CompressedData &data,
         gpu_decompression::GpuDecompressionOptions options) {
        return gpu_decompression::decompress_to_gpu_layout(data, options);
      },
      "Full GPU decompression of the shared CompressedData format to "
      "GfaGraph_gpu.\n"
      "CPU-produced and GPU-produced .gfaz files are both supported.",
      py::arg("data"),
      py::arg("options") = gpu_decompression::GpuDecompressionOptions{});

  m.def(
      "decompress_to_host_graph_gpu",
      [](const gfaz::CompressedData &data,
         gpu_decompression::GpuDecompressionOptions options) {
        return gpu_decompression::decompress_to_host_graph(data, options);
      },
      "Full GPU decompression of the shared CompressedData format to "
      "GfaGraph.\n"
      "Supports both legacy whole-device and rolling traversal expansion.",
      py::arg("data"),
      py::arg("options") = gpu_decompression::GpuDecompressionOptions{});

  m.attr("CompressedData_gpu") = m.attr("CompressedData");
  m.attr("CompressedOptionalFieldColumnGpu") =
      m.attr("CompressedOptionalFieldColumn");

  m.def("set_gpu_decompression_debug",
        &gpu_decompression::set_gpu_decompression_debug,
        "Enable verbose GPU decompression timing output.", py::arg("enabled"));

  m.def(
      "verify_gpu_round_trip",
      [](const GfaGraph_gpu &original,
         const GfaGraph_gpu &decompressed) -> bool {
        bool success = true;

        // Compare metadata
        if (original.num_segments != decompressed.num_segments) {
          std::cerr
              << "GPU Verification Failed: num_segments mismatch. Original: "
              << original.num_segments
              << ", Decompressed: " << decompressed.num_segments << std::endl;
          success = false;
        }
        if (original.num_paths != decompressed.num_paths) {
          std::cerr << "GPU Verification Failed: num_paths mismatch. Original: "
                    << original.num_paths
                    << ", Decompressed: " << decompressed.num_paths
                    << std::endl;
          success = false;
        }
        if (original.num_walks != decompressed.num_walks) {
          std::cerr << "GPU Verification Failed: num_walks mismatch. Original: "
                    << original.num_walks
                    << ", Decompressed: " << decompressed.num_walks
                    << std::endl;
          success = false;
        }
        if (original.num_links != decompressed.num_links) {
          std::cerr << "GPU Verification Failed: num_links mismatch. Original: "
                    << original.num_links
                    << ", Decompressed: " << decompressed.num_links
                    << std::endl;
          success = false;
        }

        // Compare paths (most critical!)
        if (original.paths.data != decompressed.paths.data) {
          std::cerr
              << "GPU Verification Failed: paths.data mismatch. Original size: "
              << original.paths.data.size()
              << ", Decompressed size: " << decompressed.paths.data.size()
              << std::endl;
          // Find first mismatch
          for (size_t i = 0; i < std::min(original.paths.data.size(),
                                          decompressed.paths.data.size());
               ++i) {
            if (original.paths.data[i] != decompressed.paths.data[i]) {
              std::cerr << "  First mismatch at index " << i << ": "
                        << original.paths.data[i] << " vs "
                        << decompressed.paths.data[i] << std::endl;
              break;
            }
          }
          success = false;
        }
        if (original.paths.lengths != decompressed.paths.lengths) {
          std::cerr << "GPU Verification Failed: paths.lengths mismatch."
                    << std::endl;
          success = false;
        }

        // Compare header line
        if (original.header_line != decompressed.header_line) {
          std::cerr << "GPU Verification Failed: header_line mismatch."
                    << std::endl;
          success = false;
        }

        // Compare segment names
        if (original.node_names.data != decompressed.node_names.data ||
            original.node_names.lengths != decompressed.node_names.lengths) {
          std::cerr << "GPU Verification Failed: node_names mismatch."
                    << std::endl;
          success = false;
        }

        // Compare path names
        if (original.path_names.data != decompressed.path_names.data) {
          std::cerr << "GPU Verification Failed: path_names.data mismatch."
                    << std::endl;
          success = false;
        }
        if (original.path_names.lengths != decompressed.path_names.lengths) {
          std::cerr << "GPU Verification Failed: path_names.lengths mismatch."
                    << std::endl;
          success = false;
        }

        // Compare path overlaps
        if (original.path_overlaps.data != decompressed.path_overlaps.data) {
          std::cerr << "GPU Verification Failed: path_overlaps.data mismatch."
                    << std::endl;
          success = false;
        }
        if (original.path_overlaps.lengths !=
            decompressed.path_overlaps.lengths) {
          std::cerr
              << "GPU Verification Failed: path_overlaps.lengths mismatch."
              << std::endl;
          success = false;
        }

        // Compare walk metadata
        if (original.walk_sample_ids.data !=
                decompressed.walk_sample_ids.data ||
            original.walk_sample_ids.lengths !=
                decompressed.walk_sample_ids.lengths) {
          std::cerr << "GPU Verification Failed: walk_sample_ids mismatch."
                    << std::endl;
          success = false;
        }
        if (original.walk_hap_indices != decompressed.walk_hap_indices) {
          std::cerr << "GPU Verification Failed: walk_hap_indices mismatch."
                    << std::endl;
          success = false;
        }
        if (original.walk_seq_ids.data != decompressed.walk_seq_ids.data ||
            original.walk_seq_ids.lengths !=
                decompressed.walk_seq_ids.lengths) {
          std::cerr << "GPU Verification Failed: walk_seq_ids mismatch."
                    << std::endl;
          success = false;
        }
        if (original.walk_seq_starts != decompressed.walk_seq_starts) {
          std::cerr << "GPU Verification Failed: walk_seq_starts mismatch."
                    << std::endl;
          success = false;
        }
        if (original.walk_seq_ends != decompressed.walk_seq_ends) {
          std::cerr << "GPU Verification Failed: walk_seq_ends mismatch."
                    << std::endl;
          success = false;
        }

        // Compare node sequences
        if (original.node_sequences.data != decompressed.node_sequences.data) {
          std::cerr << "GPU Verification Failed: node_sequences.data mismatch. "
                       "Sizes: "
                    << original.node_sequences.data.size() << " vs "
                    << decompressed.node_sequences.data.size() << std::endl;
          success = false;
        }
        if (original.node_sequences.lengths !=
            decompressed.node_sequences.lengths) {
          std::cerr
              << "GPU Verification Failed: node_sequences.lengths mismatch."
              << std::endl;
          success = false;
        }

        // Compare links
        if (original.link_from_ids != decompressed.link_from_ids) {
          std::cerr
              << "GPU Verification Failed: link_from_ids mismatch. Sizes: "
              << original.link_from_ids.size() << " vs "
              << decompressed.link_from_ids.size() << std::endl;
          success = false;
        }
        if (original.link_to_ids != decompressed.link_to_ids) {
          std::cerr << "GPU Verification Failed: link_to_ids mismatch."
                    << std::endl;
          success = false;
        }
        if (original.link_from_orients != decompressed.link_from_orients) {
          std::cerr << "GPU Verification Failed: link_from_orients mismatch."
                    << std::endl;
          success = false;
        }
        if (original.link_to_orients != decompressed.link_to_orients) {
          std::cerr << "GPU Verification Failed: link_to_orients mismatch."
                    << std::endl;
          success = false;
        }

        // Compare segment optional fields
        if (original.segment_optional_fields.size() !=
            decompressed.segment_optional_fields.size()) {
          std::cerr << "GPU Verification Failed: segment_optional_fields count "
                       "mismatch. "
                    << original.segment_optional_fields.size() << " vs "
                    << decompressed.segment_optional_fields.size() << std::endl;
          success = false;
        } else {
          for (size_t i = 0; i < original.segment_optional_fields.size(); ++i) {
            const auto &orig_col = original.segment_optional_fields[i];
            const auto &decomp_col = decompressed.segment_optional_fields[i];
            if (orig_col.tag != decomp_col.tag ||
                orig_col.type != decomp_col.type) {
              std::cerr << "GPU Verification Failed: segment_optional_fields["
                        << i << "] tag/type mismatch." << std::endl;
              success = false;
            }
            // Check type-specific data
            if (orig_col.int_values != decomp_col.int_values) {
              std::cerr << "GPU Verification Failed: segment_optional_fields["
                        << i << "] (" << orig_col.tag
                        << ") int_values mismatch." << std::endl;
              success = false;
            }
          }
        }

        // Compare J-lines (structured columnar)
        if (original.jump_from_ids != decompressed.jump_from_ids) {
          std::cerr << "GPU Verification Failed: jump_from_ids mismatch."
                    << std::endl;
          success = false;
        }
        if (original.jump_to_ids != decompressed.jump_to_ids) {
          std::cerr << "GPU Verification Failed: jump_to_ids mismatch."
                    << std::endl;
          success = false;
        }
        if (original.jump_from_orients != decompressed.jump_from_orients) {
          std::cerr << "GPU Verification Failed: jump_from_orients mismatch."
                    << std::endl;
          success = false;
        }
        if (original.jump_to_orients != decompressed.jump_to_orients) {
          std::cerr << "GPU Verification Failed: jump_to_orients mismatch."
                    << std::endl;
          success = false;
        }
        if (original.jump_distances.data != decompressed.jump_distances.data ||
            original.jump_distances.lengths !=
                decompressed.jump_distances.lengths) {
          std::cerr << "GPU Verification Failed: jump_distances mismatch."
                    << std::endl;
          success = false;
        }
        if (original.jump_rest_fields.data !=
                decompressed.jump_rest_fields.data ||
            original.jump_rest_fields.lengths !=
                decompressed.jump_rest_fields.lengths) {
          std::cerr << "GPU Verification Failed: jump_rest_fields mismatch."
                    << std::endl;
          success = false;
        }

        // Compare C-lines (structured columnar)
        if (original.containment_container_ids !=
            decompressed.containment_container_ids) {
          std::cerr
              << "GPU Verification Failed: containment_container_ids mismatch."
              << std::endl;
          success = false;
        }
        if (original.containment_contained_ids !=
            decompressed.containment_contained_ids) {
          std::cerr
              << "GPU Verification Failed: containment_contained_ids mismatch."
              << std::endl;
          success = false;
        }
        if (original.containment_container_orients !=
            decompressed.containment_container_orients) {
          std::cerr << "GPU Verification Failed: containment_container_orients "
                       "mismatch."
                    << std::endl;
          success = false;
        }
        if (original.containment_contained_orients !=
            decompressed.containment_contained_orients) {
          std::cerr << "GPU Verification Failed: containment_contained_orients "
                       "mismatch."
                    << std::endl;
          success = false;
        }
        if (original.containment_positions !=
            decompressed.containment_positions) {
          std::cerr
              << "GPU Verification Failed: containment_positions mismatch."
              << std::endl;
          success = false;
        }
        if (original.containment_overlaps.data !=
                decompressed.containment_overlaps.data ||
            original.containment_overlaps.lengths !=
                decompressed.containment_overlaps.lengths) {
          std::cerr << "GPU Verification Failed: containment_overlaps mismatch."
                    << std::endl;
          success = false;
        }
        if (original.containment_rest_fields.data !=
                decompressed.containment_rest_fields.data ||
            original.containment_rest_fields.lengths !=
                decompressed.containment_rest_fields.lengths) {
          std::cerr
              << "GPU Verification Failed: containment_rest_fields mismatch."
              << std::endl;
          success = false;
        }

        if (success) {
          GFAZ_LOG("GPU Verification PASSED: All fields match exactly.");
        }
        return success;
      },
      "Verify that two GfaGraph_gpu objects are identical.\n"
      "Returns True if all fields match, False otherwise with error details.",
      py::arg("original"), py::arg("decompressed"));
#endif

  bind_path_reader(m);
}
