#ifndef GFA_WRITER_HPP
#define GFA_WRITER_HPP

#include "core/model/compressed_data.hpp"
#include "core/model/gfa_graph.hpp"
#include <iosfwd>
#include <string>

void write_gfa(const gfaz::GfaGraph &graph, const std::string &output_path);
void write_gfa_from_compressed_data(const gfaz::CompressedData &data,
                                    const std::string &output_path,
                                    int num_threads = 0);
// Same, to a stream the caller owns, such as std::cout. The stream is
// flushed but not closed.
void write_gfa_from_compressed_data(const gfaz::CompressedData &data,
                                    std::ostream &output, int num_threads = 0);

#endif
