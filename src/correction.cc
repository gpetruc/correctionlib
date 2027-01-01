#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#ifndef __clang__
#pragma GCC diagnostic ignored "-Wclass-memaccess"
#endif
#include <rapidjson/document.h>
#pragma GCC diagnostic pop
#include <rapidjson/filereadstream.h>
#include <rapidjson/error/en.h>
#include <optional>
#include <algorithm>
#include <deque>
#include <stdexcept>
#include <cmath>
#include <cstdlib> // std::abort
#include <cstring> // std::memcpy
#include <random>
#include "correction.h"
#include "correction_jit.h"
#define XXH_INLINE_ALL 1
#include "xxhash.h"
#include "pcg_random.hpp"
#if __has_include(<zlib.h>)
#include <zlib.h>
#include "gzfilereadstream.h"
#define WITH_ZLIB 1
#endif
#include "correction_detail.h"

using namespace correction;

namespace {
  //! helper function for parsing flow behavior from string
  detail::FlowBehavior parse_flow_behavior(const rapidjson::Value& flowbehavior) {
    if ( flowbehavior == "clamp" ) {
      return detail::FlowBehavior::clamp;
    }
    else if ( flowbehavior == "error" ) {
      return detail::FlowBehavior::error;
    }
    else if ( flowbehavior == "wrap" ) {
      return detail::FlowBehavior::wrap;
    }
    else {
      return detail::FlowBehavior::value;
    }
  }

  void throw_parse_error(const rapidjson::ParseResult& result) {
    throw std::runtime_error(
        std::string("JSON parse error: ") + rapidjson::GetParseError_En(result.Code())
        + " at offset " + std::to_string(result.Offset())
        );
  }

  //! Parse a JSON document from an in-memory string, requiring the top-level value to be an object
  rapidjson::Document parse_json_object(const char * data, const char * what) {
    rapidjson::Document json;
    rapidjson::ParseResult ok = json.Parse<rapidjson::kParseNanAndInfFlag>(data);
    if (!ok) { throw_parse_error(ok); }
    if ( ! json.IsObject() ) { throw std::runtime_error(std::string("Expected ") + what + " object"); }
    return json;
  }

  //! Read a JSON array of numbers into a vector, rejecting anything else
  std::vector<double> parse_number_array(const rapidjson::Value::ConstArray& items, const char * what) {
    std::vector<double> out;
    out.reserve(items.Size());
    for (const auto& item : items) {
      if ( ! item.IsNumber() ) {
        throw std::runtime_error(std::string("Expected number in ") + what);
      }
      out.push_back(item.GetDouble());
    }
    return out;
  }

  //! Look up an input variable by a JSON value that must be a string
  size_t find_input_index(const rapidjson::Value& name, const std::vector<Variable>& inputs, const char * what) {
    if ( ! name.IsString() ) {
      throw std::runtime_error(std::string("Expected string for ") + what);
    }
    return detail::find_input_index(std::string_view(name.GetString(), name.GetStringLength()), inputs);
  }

  Content resolve_content(const rapidjson::Value& json, const Correction& context) {
    if ( json.IsNumber() ) { return json.GetDouble(); }
    else if ( json.IsObject() && json.HasMember("nodetype") ) {
      auto obj = JSONObject(json.GetObject());
      auto type = obj.getRequired<std::string_view>("nodetype");
      if ( type == "binning" ) { return Binning(obj, context); }
      else if ( type == "multibinning" ) { return MultiBinning(obj, context); }
      else if ( type == "category" ) { return Category(obj, context); }
      else if ( type == "formula" ) { return Formula(obj, context); }
      else if ( type == "formularef" ) { return FormulaRef(obj, context); }
      else if ( type == "transform" ) { return Transform(obj, context); }
      else if ( type == "hashprng" ) { return HashPRNG(obj, context); }
      else if ( type == "lwtnn") { return LWTNN(obj, context); }
      else { throw std::runtime_error("Unrecognized Content object nodetype"); }
    }
    throw std::runtime_error("Invalid Content node type");
  }

  struct node_evaluate {
    double operator() (double node) { return node; }

    template <class Node>
    double operator() (const Node &node) {
      return node.evaluate(values);
    }

    const std::vector<Variable::Type>& values;
  };

  //! helper for bind/rbind: does the formula reference the input with the given (absolute) index?
  bool ast_uses_input(const FormulaAst& ast, std::size_t targetIdx) {
    if ( ast.nodetype() == FormulaAst::NodeType::Variable && std::get<std::size_t>(ast.data()) == targetIdx ) {
      return true;
    }
    for (const auto& child : ast.children()) {
      if ( ast_uses_input(child, targetIdx) ) { return true; }
    }
    return false;
  }

  //! helper for bind/rbind: human-readable value for error messages and bound correction names
  std::string value_to_string(const Variable::Type& value) {
    return std::visit([](const auto& arg) -> std::string {
      using T = std::decay_t<decltype(arg)>;
      if constexpr ( std::is_same_v<T, std::string> ) { return arg; }
      else { return std::to_string(arg); }
    }, value);
  }

  //! type code used by assertArgs and by the "expected inputs" lists in error messages
  char type_code(Variable::VarType type) {
    switch ( type ) {
      case Variable::VarType::real: return 'D';
      case Variable::VarType::integer: return 'I';
      case Variable::VarType::string: return 'S';
    }
    return '?';
  }

  //! human-readable list of inputs for error messages, e.g. "eta/D, pt/D, scale_factors/S"
  std::string format_inputs(const std::vector<Variable>& inputs) {
    std::string out;
    for (size_t i = 0; i < inputs.size(); ++i) {
      if ( i > 0 ) { out += ", "; }
      out += inputs[i].name() + "/" + type_code(inputs[i].type());
    }
    return out;
  }

  //! human-readable list of positional (name, type) pairs passed to assertArgs
  std::string format_args(const detail::EvalArg* args, size_t nargs) {
    std::string out;
    for (size_t i = 0; i < nargs; i += 2) {
      if ( i > 0 ) { out += ", "; }
      out += args[i].kind == detail::EvalArg::Kind::String ? std::string(args[i].as_str) : std::string("?");
      out += "/";
      if ( i + 1 < nargs && args[i + 1].kind == detail::EvalArg::Kind::Integer ) { out += char(args[i + 1].as_int); }
      else if ( i + 1 < nargs && args[i + 1].kind == detail::EvalArg::Kind::String ) { out += std::string(args[i + 1].as_str); }
      else { out += "?"; }
    }
    return out;
  }

  // Per-thread scratch storage for Transform::evaluate.
  // Depth indexing keeps nested Transform evaluations re-entrant-safe.
  class TransformScratch {
  public:
    explicit TransformScratch(const std::vector<Variable::Type>& values):
      slot_(acquire_slot())
    {
      slot_ = values;
    }

    ~TransformScratch() {
      release_slot();
    }

    std::vector<Variable::Type>& values() {
      return slot_;
    }

  private:
    static std::vector<Variable::Type>& acquire_slot() {
      if (depth_ == slots_.size()) {
        slots_.emplace_back();
      }
      return slots_[depth_++];
    }

    static void release_slot() {
      depth_--;
    }

    std::vector<Variable::Type>& slot_;
    static thread_local std::deque<std::vector<Variable::Type>> slots_;
    static thread_local std::size_t depth_;
  };

  thread_local std::deque<std::vector<Variable::Type>> TransformScratch::slots_;
  thread_local std::size_t TransformScratch::depth_ = 0;

  std::size_t find_bin_idx(double value,
                           const detail::EdgesType &bins_,
                           const detail::FlowBehavior &flow,
                           std::size_t variableIdx,
                           const char *name)
  {
    if ( auto *bins = std::get_if<detail::UniformBins>(&bins_) ) { // uniform binning
      if (value < bins->low || value >= bins->high) {
        switch (flow) {
          case detail::FlowBehavior::value:
            return bins->n; // the default value is stored at the end of the content array, after the last bin
          case detail::FlowBehavior::clamp:
            return value < bins->low ? 0 : bins->n - 1; // assuming we always have at least 1 bin
          case detail::FlowBehavior::wrap:
            break;
          case detail::FlowBehavior::error:
            const std::string belowOrAbove = value < bins->low ? "below" : "above";
            auto msg = "Index " + belowOrAbove + " bounds in " + name + " for input argument " + std::to_string(variableIdx) + " value: " + std::to_string(value);
            throw std::runtime_error(std::move(msg));
        }
      }

      double norm_value = ((value - bins->low) / (bins->high - bins->low));
      if (flow == detail::FlowBehavior::wrap && (value < bins->low || value >= bins->high)) {
        norm_value -= std::floor(norm_value);
      }
      // norm_value is in [0, 1) mathematically, but floating point rounding can
      // produce exactly 1.0 for values just below the upper edge (or after wrapping),
      // which would alias the default-value slot at index n
      return std::min<std::size_t>(bins->n * norm_value, bins->n - 1);
    }

    // otherwise we have non-uniform binning
    using namespace std::string_literals;
    const auto& bins = std::get<detail::NonUniformBins>(bins_);
    if ( flow == detail::FlowBehavior::wrap ) {
      double low = bins[0];
      double high = bins[bins.size() - 1];
      double norm_value = (value - low) / (high - low);
      norm_value -= std::floor(norm_value);
      // mathematically in [low, high), but rounding can land exactly on high,
      // in which case the overflow handling below clamps into the last bin
      value = low + norm_value * (high - low);
    }

    // branchless binary search, equivalent to std::upper_bound
    auto it = std::begin(bins);
    auto len = bins.size();
    while ( len > 1 ) {
      const auto half = len / 2;
      it = (value < it[half]) ? it : it + half;
      len -= half;
    }
    if ( len == 1 && !(value < *it) ) ++it;
    if ( it == std::begin(bins) ) { // underflow
      if ( flow == detail::FlowBehavior::value ) {
        return bins.size() - 1; // the default value is stored at the end of the content array, after the last bin
      }
      else if ( flow == detail::FlowBehavior::error ) {
        throw std::runtime_error("Index below bounds in "s + name + " for input argument " + std::to_string(variableIdx) + " value: " + std::to_string(value));
      }
      else { // clamp (or wrap, which cannot underflow after rewrapping above)
        it++;
      }
    }
    else if ( it == std::end(bins) ) { // overflow
      if ( flow == detail::FlowBehavior::value ) {
        return bins.size() - 1;
      }
      else if ( flow == detail::FlowBehavior::error ) {
        throw std::runtime_error("Index above bounds in "s + name + " for input argument " + std::to_string(variableIdx) + " value: " + std::to_string(value));
      }
      else { // clamp, or wrap where rounding landed exactly on the upper edge
        it--;
      }
    }

    // -1 because upper_bound returns the edge _after_ the bin we are interested in
    const std::size_t binIdx = std::distance(std::begin(bins), it) - 1;
    return binIdx;
  }

  std::size_t find_bin_idx(const Variable::Type& value_variant,
                           const detail::EdgesType &bins_,
                           const detail::FlowBehavior &flow,
                           std::size_t variableIdx,
                           const char *name)
  {
    double value = std::visit([](auto&& arg) -> double {
      using T = std::decay_t<decltype(arg)>;
      if constexpr (std::is_same_v<T, int64_t>) return static_cast<double>(arg);
      else if constexpr (std::is_same_v<T, double>) return arg;
      else throw std::logic_error("I should not have ever seen a string");
      }, value_variant);
    return find_bin_idx(value, bins_, flow, variableIdx, name);
  }

  //! helpers for the positional (varargs) evaluation, see the variadic Correction::evaluate() overload
  [[noreturn]] void throw_wrong_arg(std::size_t pos, const char* expected, const detail::EvalArg& arg) {
    static const char* kinds[] = {"a real number", "an integer", "a string"};
    throw std::runtime_error("Wrong type for input argument " + std::to_string(pos) + ": expected "
        + expected + ", got " + kinds[static_cast<int>(arg.kind)]);
  }

  double arg_as_number(const detail::EvalArg& arg, std::size_t pos) {
    if ( arg.kind == detail::EvalArg::Kind::String ) { throw_wrong_arg(pos, "a real number", arg); }
    return arg.as_real; // as_real is filled for both real and integer arguments
  }

  int64_t arg_as_integer(const detail::EvalArg& arg, std::size_t pos) {
    if ( arg.kind != detail::EvalArg::Kind::Integer ) { throw_wrong_arg(pos, "an integer", arg); }
    return arg.as_int;
  }

  std::string_view arg_as_string(const detail::EvalArg& arg, std::size_t pos) {
    if ( arg.kind != detail::EvalArg::Kind::String ) { throw_wrong_arg(pos, "a string", arg); }
    return arg.as_str;
  }

  double parse_edge(const rapidjson::Value& edge) {
    if ( edge.IsNumber() ) {
      return edge.GetDouble();
    } else if ( edge.IsString() ) {
      std::string_view str(edge.GetString(), edge.GetStringLength());
      if ((str == "inf") || (str == "+inf")) return std::numeric_limits<double>::infinity();
      else if (str == "-inf") return -std::numeric_limits<double>::infinity();
    }
    throw std::runtime_error("Invalid edge type");
  }

  std::vector<double> parse_bin_edges(const rapidjson::Value::ConstArray& edges) {
    std::vector<double> result;
    result.reserve(edges.Size());
    for (const auto& edge : edges) {
      double val = parse_edge(edge);
      if ( result.size() > 0 && result.back() >= val ) {
        throw std::runtime_error("binning edges are not monotone increasing");
      }
      result.push_back(val);
    }
    return result;
  }
} // end of anonymous namespace

namespace correction {
namespace detail {
  Variable::Type toVariableType(const EvalArg& arg) {
    switch ( arg.kind ) {
      case EvalArg::Kind::Real: return arg.as_real;
      case EvalArg::Kind::Integer: return arg.as_int;
      case EvalArg::Kind::String: return std::string(arg.as_str);
    }
    return 0.; // unreachable
  }
}
}

Variable::Variable(const JSONObject& json) :
  name_(json.getRequired<const char *>("name")),
  description_(json.getOptional<const char*>("description").value_or(""))
{
  auto type = json.getRequired<std::string_view>("type");
  if (type == "string") { type_ = VarType::string; }
  else if (type == "int") { type_ = VarType::integer; }
  else if (type == "real") { type_ = VarType::real; }
  else { throw std::runtime_error("Unrecognized variable type"); }
}

std::string Variable::typeStr() const {
  if ( type_ == VarType::string ) { return "string"; }
  else if ( type_ == VarType::integer ) { return "int"; }
  else if ( type_ == VarType::real ) { return "real"; }
  return "";
}

void Variable::validate(const Type& t) const {
  if ( std::holds_alternative<std::string>(t) ) {
    if ( type_ != VarType::string ) {
      throw std::runtime_error("Input " + name() + " has wrong type: got string expected " + typeStr());
    }
  }
  else if ( std::holds_alternative<int64_t>(t) ) {
    if ( type_ != VarType::integer ) {
      throw std::runtime_error("Input " + name() + " has wrong type: got int expected " + typeStr());
    }
  }
  else if ( std::holds_alternative<double>(t) ) {
    if ( type_ != VarType::real ) {
      throw std::runtime_error("Input " + name() + " has wrong type: got real-valued expected " + typeStr());
    }
  }
}

void Variable::validate(const detail::EvalArg& t) const {
  switch ( t.kind ) {
    case detail::EvalArg::Kind::String:
      if ( type_ != VarType::string ) {
        throw std::runtime_error("Input " + name() + " has wrong type: got string expected " + typeStr());
      }
      break;
    case detail::EvalArg::Kind::Integer:
      if ( type_ != VarType::integer ) {
        throw std::runtime_error("Input " + name() + " has wrong type: got int expected " + typeStr());
      }
      break;
    case detail::EvalArg::Kind::Real:
      if ( type_ != VarType::real ) {
        throw std::runtime_error("Input " + name() + " has wrong type: got real-valued expected " + typeStr());
      }
      break;
  }
}

Variable Variable::from_string(const char * data) {
  return Variable(parse_json_object(data, "Variable"));
}

Formula::Formula(const JSONObject& json, const Correction& context, bool generic)
  : Formula(json, context.inputs(), generic) {}

Formula::Formula(const JSONObject& json, const std::vector<Variable>& inputs, bool generic) :
  expression_(json.getRequired<const char *>("expression")),
  generic_(generic)
{
  auto parser_type = json.getRequired<std::string_view>("parser");
  if (parser_type == "TFormula") { type_ = FormulaAst::ParserType::TFormula; }
  else if (parser_type == "numexpr") {
    type_ = FormulaAst::ParserType::numexpr;
    throw std::runtime_error("numexpr formula parser is not yet supported");
  }
  else { throw std::runtime_error("Unrecognized formula parser type"); }

  std::vector<size_t> variableIdx;
  for (const auto& item : json.getRequired<rapidjson::Value::ConstArray>("variables")) {
    auto idx = find_input_index(item, inputs, "Formula variable name");
    if ( inputs[idx].type() != Variable::VarType::real ) {
      throw std::runtime_error("Formulas only accept real-valued inputs, got type "
          + inputs[idx].typeStr() + " for variable " + inputs[idx].name());
    }
    variableIdx.push_back(idx);
  }

  std::vector<double> params;
  if ( auto items = json.getOptional<rapidjson::Value::ConstArray>("parameters") ) {
    params = parse_number_array(*items, "Formula parameters");
  }

  params_ = params;
  ast_ = std::make_unique<FormulaAst>(FormulaAst::parse(type_, expression_, params, variableIdx, !generic));
  {
    // JIT codegen uses a parameterised (p[index]) view so one compiled function
    // serves every parametrisation of the same expression (the cache key is this
    // body; the known JME bodies are pre-inserted as builtins).
    auto codegen = FormulaAst::parse(type_, expression_, {}, variableIdx, false);
    if ( auto jit = jit::compile(codegen); jit.fn ) {
      jit_fn_ = jit.fn;
      jit_vars_ = std::move(jit.vars);
    }
  }
}

Formula::Formula(const Formula& other) :
  expression_(other.expression_),
  type_(other.type_),
  ast_(std::make_unique<FormulaAst>(*other.ast_)),
  generic_(other.generic_),
  jit_fn_(other.jit_fn_),
  jit_vars_(other.jit_vars_),
  params_(other.params_)
{}

Formula& Formula::operator=(const Formula& other) {
  if ( this != &other ) {
    expression_ = other.expression_;
    type_ = other.type_;
    ast_ = std::make_unique<FormulaAst>(*other.ast_);
    generic_ = other.generic_;
    jit_fn_ = other.jit_fn_;
    jit_vars_ = other.jit_vars_;
    params_ = other.params_;
  }
  return *this;
}

Formula::Ref Formula::from_string(const char * data, std::vector<Variable>& inputs) {
  return std::make_shared<Formula>(parse_json_object(data, "Formula"), inputs);
}

double Formula::evaluate(const std::vector<Variable::Type>& values) const {
  if ( generic_ ) {
    throw std::runtime_error("Generic formulas must be evaluated with parameters");
  }
  if ( jit_fn_ ) {
    double v[jit::kJitMaxVars];
    for ( std::size_t i = 0; i < jit_vars_.size(); ++i ) v[i] = std::get<double>(values[jit_vars_[i]]);
    return jit_fn_(v, params_.data());
  }
  return ast_->evaluate(values, {});
}

double Formula::evaluate(const std::vector<Variable::Type>& values, const std::vector<double>& params) const {
  if ( jit_fn_ ) {
    double v[jit::kJitMaxVars];
    for ( std::size_t i = 0; i < jit_vars_.size(); ++i ) v[i] = std::get<double>(values[jit_vars_[i]]);
    return jit_fn_(v, params.data());
  }
  return ast_->evaluate(values, params);
}

FormulaRef::FormulaRef(const JSONObject& json, const Correction& context) {
  const auto index = json.getRequired<unsigned>("index");
  try {
    formula_ = context.formula_ref(index);
  } catch (const std::out_of_range&) {
    throw std::runtime_error("FormulaRef index " + std::to_string(index)
        + " is out of range of the Correction generic_formulas list");
  }
  parameters_ = parse_number_array(json.getRequired<rapidjson::Value::ConstArray>("parameters"), "FormulaRef parameters");
}

double FormulaRef::evaluate(const std::vector<Variable::Type>& values) const {
  return formula_->evaluate(values, parameters_);
}

Transform::Transform(const JSONObject& json, const Correction& context) {
  variableIdx_ = detail::find_input_index(json.getRequired<std::string_view>("input"), context.inputs());
  const auto& variable = context.inputs()[variableIdx_];
  if ( variable.type() == Variable::VarType::string ) {
    throw std::runtime_error("Transform cannot rewrite string inputs");
  }
  rule_ = std::make_shared<const Content>(resolve_content(json.getRequiredValue("rule"), context));
  content_ = std::make_shared<const Content>(resolve_content(json.getRequiredValue("content"), context));
}

double Transform::evaluate(const std::vector<Variable::Type>& values) const {
  TransformScratch scratch(values);
  auto& new_values = scratch.values();

  double vnew = std::visit(node_evaluate{values}, *rule_);
  auto& v = new_values[variableIdx_];
  if ( std::holds_alternative<double>(v) ) {
    v = vnew;
  }
  else if ( std::holds_alternative<int64_t>(v) ) {
    v = (int64_t) std::round(vnew);
  }
  else {
    throw std::logic_error("I should not have ever seen a string");
  }
  return std::visit(node_evaluate{new_values}, *content_);
}

HashPRNG::HashPRNG(const JSONObject& json, const Correction& context)
{
  const auto& inputs = json.getRequired<rapidjson::Value::ConstArray>("inputs");
  variablesIdx_.reserve(inputs.Size());
  for (const auto& input : inputs) {
    if ( ! input.IsString() ) { throw std::runtime_error("invalid hashprng input type"); }
    size_t idx = detail::find_input_index(input.GetString(), context.inputs());
    if ( context.inputs().at(idx).type() == Variable::VarType::string ) {
      throw std::runtime_error("HashPRNG cannot use string inputs as entropy sources");
    }
    variablesIdx_.push_back(idx);
  }
  auto dist = json.getRequired<std::string_view>("distribution");
  if (dist == "stdflat") { dist_ = Distribution::stdflat; }
  else if (dist == "stdnormal") { dist_ = Distribution::stdnormal; }
  else if (dist == "normal") { dist_ = Distribution::normal; }
  else { throw std::runtime_error("invalid distribution type for hashprng"); }

}

double HashPRNG::evaluate(const std::vector<Variable::Type>& values) const {
  pcg32_oneseq gen;
  size_t nbytes = sizeof(uint64_t)*variablesIdx_.size();
  uint64_t* seedData = (uint64_t*) alloca(nbytes);
  for(size_t i=0; i<variablesIdx_.size(); ++i) {
    if ( auto v = std::get_if<int64_t>(&values[variablesIdx_[i]]) ) {
      seedData[i] = static_cast<uint64_t>(*v);
    }
    else if ( auto v = std::get_if<double>(&values[variablesIdx_[i]]) ) {
      static_assert(sizeof(double) == sizeof(uint64_t));
      std::memcpy(&seedData[i], v, sizeof(uint64_t));
    }
    else { throw std::logic_error("I should not have ever seen a string"); }
  }
  gen.seed(XXH64((const void*) seedData, nbytes, 0ul));
  switch (dist_) {
    case Distribution::stdflat:
      return std::uniform_real_distribution<>()(gen);
    case Distribution::stdnormal:
      // if not a temporary, it may reuse the spare value
      return std::normal_distribution<>()(gen);
    case Distribution::normal:
      double u, v, s;
      do {
        // cheap but wrong-ish https://www.pcg-random.org/using-pcg-c.html#generating-doubles
        u = std::ldexp(gen(), -31) - 1;
        v = std::ldexp(gen(), -31) - 1;
        s = u*u + v*v;
      } while ( s>= 1.0 || s == 0.0 );
      return u * std::sqrt(-2.0 * std::log(s) / s);
    default:
      std::abort(); // never reached if the switch is exhaustive
  };
}

Binning::Binning(const JSONObject& json, const Correction& context)
{
  const auto& content = json.getRequired<rapidjson::Value::ConstArray>("content");

  // set bins_
  const auto &edgesObj = json.getRequiredValue("edges");
  if ( edgesObj.IsArray() ) { // non-uniform binning
    std::vector<double> edges = parse_bin_edges(edgesObj.GetArray());
    if ( edges.size() != content.Size() + 1 ) {
      throw std::runtime_error("Inconsistency in Binning: number of content nodes does not match binning");
    }
    detail::NonUniformBins bins{std::move(edges)};
    bins_ = std::move(bins);
  } else if ( edgesObj.IsObject() ) { // UniformBinning
    const JSONObject uniformBins{edgesObj.GetObject()};
    const auto n = uniformBins.getRequired<uint32_t>("n");
    if ( n == 0 ) {
      throw std::runtime_error("Error when processing Binning with UniformBinning: number of bins is zero");
    }
    if ( n != content.Size() ) {
      throw std::runtime_error("Inconsistency in Binning: number of content nodes does not match binning");
    }
    const auto low = uniformBins.getRequired<double>("low");
    const auto high = uniformBins.getRequired<double>("high");
    bins_ = detail::UniformBins{n, low, high};
  } else {
    throw std::runtime_error ("Error when processing Binning: edges are neither an array nor a UniformBinning object");
  }

  variableIdx_ = detail::find_input_index(json.getRequired<std::string_view>("input"), context.inputs());
  if ( context.inputs().at(variableIdx_).type() == Variable::VarType::string ) {
    throw std::runtime_error("Binning cannot use string inputs as binning variables");
  }
  Content default_value{0.};
  const auto& flowbehavior = json.getRequiredValue("flow");
  flow_ = parse_flow_behavior(flowbehavior);
  if (flow_ == detail::FlowBehavior::value) {
      default_value = resolve_content(flowbehavior, context);
  }

  // set bin contents
  for (size_t i=0; i < content.Size(); ++i)
    contents_.push_back(resolve_content(content[i], context));
  contents_.push_back(std::move(default_value));
}

double Binning::evaluate(const std::vector<Variable::Type>& values) const
{
  return std::visit(node_evaluate{values}, *childAt(values[variableIdx_]));
}

const Content* Binning::childAt(const Variable::Type& value) const
{
  std::size_t binIdx = find_bin_idx(value, bins_, flow_, variableIdx_, "Binning");
  return &contents_[binIdx];
}

MultiBinning::MultiBinning(const JSONObject& json, const Correction& context)
{
  const auto& inputs = json.getRequired<rapidjson::Value::ConstArray>("inputs");

  const auto& edges = json.getRequired<rapidjson::Value::ConstArray>("edges");
  if ( edges.Size() != inputs.Size() ) {
    throw std::runtime_error("Inconsistency in MultiBinning: number of edge dimensions ("
        + std::to_string(edges.Size()) + ") does not match number of inputs (" + std::to_string(inputs.Size()) + ")");
  }
  axes_.reserve(edges.Size());
  size_t idx {0};
  for (const auto& dimension : edges) {
    size_t variableIdx = find_input_index(inputs[idx], context.inputs(), "MultiBinning input name");
    if ( context.inputs().at(variableIdx).type() == Variable::VarType::string ) {
      throw std::runtime_error("MultiBinning cannot use string inputs as binning variables");
    }
    if ( dimension.IsArray() ) { // non-uniform binning
      axes_.push_back({variableIdx, 0, detail::NonUniformBins(parse_bin_edges(dimension.GetArray()))});
    } else if ( dimension.IsObject() ) { // UniformBinning
      const JSONObject uniformBins{dimension.GetObject()};
      const auto n = uniformBins.getRequired<uint32_t>("n");
      if ( n == 0 ) {
        auto msg = "Error when processing MultiBinning: number of bins for dimension " + std::to_string(idx) + " is zero";
        throw std::runtime_error(std::move(msg));
      }
      const auto low = uniformBins.getRequired<double>("low");
      const auto high = uniformBins.getRequired<double>("high");
      axes_.push_back({variableIdx, 0, detail::UniformBins{n, low, high}});
    } else {
      auto msg = "Error when processing MultiBinning: edges for dimension " + std::to_string(idx) + " are neither an array nor a UniformBinning object";
      throw std::runtime_error (std::move(msg));
    }
    ++idx;
  }

  const auto& content = json.getRequired<rapidjson::Value::ConstArray>("content");
  size_t stride {1};
  for (size_t dim = axes_.size(); dim-- > 0; ) { // C-ordered: last dimension has unit stride
    axes_[dim].stride = stride;
    stride *= nbins(dim);
  }
  content_.reserve(content.Size() + 1); // + 1 for default value
  for (const auto& item : content) {
    content_.push_back(resolve_content(item, context));
  }
  if ( content_.size() != stride ) {
    throw std::runtime_error("Inconsistency in MultiBinning: number of content nodes does not match binning");
  }

  const auto& flowbehavior = json.getRequiredValue("flow");
  flow_ = parse_flow_behavior(flowbehavior);
  if (flow_ == detail::FlowBehavior::value) {
      content_.push_back(resolve_content(flowbehavior, context));
  }
}

double MultiBinning::evaluate(const std::vector<Variable::Type>& values) const
{
  size_t idx {0};
  size_t localidx {0};
  size_t dim {0};

  for (const auto& [variableIdx, stride, edgesVariant] : axes_) {
    localidx = find_bin_idx(values[variableIdx], edgesVariant, flow_, variableIdx, "MultiBinning");
    if ( localidx == nbins(dim) ) // find_bin_idx is indicating we need to return the default value
      return std::visit(node_evaluate{values}, content_.back());
    idx += localidx * stride;
    ++dim;
  }

  const Content& child = content_.at(idx);
  return std::visit(node_evaluate{values}, child);
}

size_t MultiBinning::nbins(size_t dimension) const
{
  if ( const auto *bins = std::get_if<detail::UniformBins>(&axes_[dimension].bins) )
    return bins->n; // using uniform bins

  // otherwise we must have non-uniform bins
  const auto &bins = std::get<detail::NonUniformBins>(axes_[dimension].bins);
  return bins.size() - 1;
}

Category::Category(const JSONObject& json, const Correction& context)
{
  variableIdx_ = detail::find_input_index(json.getRequired<std::string_view>("input"), context.inputs());
  const auto& variable = context.inputs()[variableIdx_];
  if ( variable.type() == Variable::VarType::string ) {
    map_ = StrMap();
  } // (default-constructed as IntMap)
  for (const auto& kv_pair : json.getRequired<rapidjson::Value::ConstArray>("content"))
  {
    if ( ! (kv_pair.IsObject() && kv_pair.HasMember("key") && kv_pair.HasMember("value")) ) {
      throw std::runtime_error("Expected CategoryItem object");
    }
    if ( kv_pair["key"].IsString() ) {
      if ( variable.type() != Variable::VarType::string ) {
        throw std::runtime_error("Category got a key of type string, but its input is type " + variable.typeStr());
      }
      std::get<StrMap>(map_).try_emplace(kv_pair["key"].GetString(), resolve_content(kv_pair["value"], context));
    }
    else if ( kv_pair["key"].IsInt64() ) {
      if ( variable.type() != Variable::VarType::integer ) {
        throw std::runtime_error("Category got a key of type int, but its input is type " + variable.typeStr());
      }
      std::get<IntMap>(map_).try_emplace(kv_pair["key"].GetInt64(), resolve_content(kv_pair["value"], context));
    }
    else {
      throw std::runtime_error("Invalid key type in Category");
    }
  }

  const auto def = json.FindMember("default");
  if ( def != json.MemberEnd() && ! def->value.IsNull() ) {
    default_ = std::make_shared<const Content>(resolve_content(def->value, context));
  }
}

double Category::evaluate(const std::vector<Variable::Type>& values) const {
  return std::visit(node_evaluate{values}, *childAt(values[variableIdx_]));
}

const Content* Category::childAt(const Variable::Type& value) const {
  const Content* child = nullptr;
  if ( auto pval = std::get_if<std::string>(&value) ) {
    const auto& m = std::get<StrMap>(map_);
    auto it = m.find(*pval);
    if ( it != m.end() ) {
      child = &it->second;
    } else if ( default_ ) {
      child = default_.get();
    } else {
      throw std::out_of_range("Index not available in Category for input argument " + std::to_string(variableIdx_) + " val: " + *pval);
    }
  }
  else if ( auto pval = std::get_if<int64_t>(&value) ) {
    const auto& m = std::get<IntMap>(map_);
    auto it = m.find(*pval);
    if ( it != m.end() ) {
      child = &it->second;
    } else if ( default_ ) {
      child = default_.get();
    } else {
      throw std::out_of_range("Index not available in Category for input argument " + std::to_string(variableIdx_) + " val: " + std::to_string(*pval));
    }
  } else {
    throw std::runtime_error("Invalid variable type");
  }

  return child;
}

const Content* Category::childAt(const detail::EvalArg& value, std::size_t argpos) const {
  const Content* child = nullptr;
  if ( const auto* smap = std::get_if<StrMap>(&map_) ) {
    const std::string_view key = arg_as_string(value, argpos);
    auto it = smap->find(key); // heterogeneous lookup, no temporary std::string
    if ( it != smap->end() ) {
      child = &it->second;
    } else if ( default_ ) {
      child = default_.get();
    } else {
      throw std::out_of_range("Index not available in Category for input argument " + std::to_string(variableIdx_) + " val: " + std::string(key));
    }
  }
  else if ( const auto* imap = std::get_if<IntMap>(&map_) ) {
    const int64_t key = arg_as_integer(value, argpos);
    auto it = imap->find(key);
    if ( it != imap->end() ) {
      child = &it->second;
    } else if ( default_ ) {
      child = default_.get();
    } else {
      throw std::out_of_range("Index not available in Category for input argument " + std::to_string(variableIdx_) + " val: " + std::to_string(key));
    }
  }

  return child;
}

Correction::Correction(const JSONObject& json) :
  name_(json.getRequired<const char *>("name")),
  description_(json.getOptional<const char*>("description").value_or("")),
  version_(json.getRequired<int>("version")),
  output_(json.getRequired<rapidjson::Value::ConstObject>("output"))
{
  if ( output_.type() != Variable::VarType::real ) { throw std::runtime_error("Outputs can only be real-valued"); }
  for (const auto& item : json.getRequired<rapidjson::Value::ConstArray>("inputs")) {
    if ( ! item.IsObject() ) { throw std::runtime_error("invalid input item type"); }
    inputs_.emplace_back(item.GetObject());
  }
  if ( const auto& items = json.getOptional<rapidjson::Value::ConstArray>("generic_formulas") ) {
    for (const auto& item : *items) {
      if ( ! item.IsObject() ) { throw std::runtime_error("invalid generic_formulas item type"); }
      formula_refs_.push_back(std::make_shared<Formula>(item.GetObject(), *this, true));
    }
  }

  data_ = resolve_content(json.getRequiredValue("data"), *this);
  fullInputs_ = inputs_;
}

Correction::Correction(const Correction& source, std::vector<std::optional<Variable::Type>> fixed, Content data) :
  name_(source.name_ + ".bound"),
  description_(source.description_),
  version_(source.version_),
  output_(source.output_),
  formula_refs_(source.formula_refs_),
  data_(std::move(data)),
  fullInputs_(source.fullInputs_),
  fixed_(std::move(fixed))
{
  for (size_t i = 0; i < fullInputs_.size(); ++i) {
    if ( ! fixed_[i] ) { inputs_.push_back(fullInputs_[i]); freeIdx_.push_back(i); }
  }
}

double Correction::evaluate(const std::vector<Variable::Type>& values) const {
  if ( values.size() != inputs_.size() ) {
    throw std::invalid_argument("Incorrect number of inputs (got " + std::to_string(values.size())
          + ", expected " + std::to_string(inputs_.size()) + ": " + format_inputs(inputs_) + ")");
  }
  for (size_t i=0; i < inputs_.size(); ++i) {
    inputs_[i].validate(values[i]);
  }
  return evaluate_unchecked(values);
}

double Correction::evaluate_unchecked(const std::vector<Variable::Type>& values) const {
  if ( fixed_.empty() ) {
    return std::visit(node_evaluate{values}, data_);
  }
  // bound correction (see bind/rbind): expand the free input values into the full input layout,
  // with the fixed slots pre-filled.
  // Per-thread scratch storage: like for CompoundCorrection, this call site is not re-entrant,
  // since the pruned evaluation tree cannot evaluate another bound correction.
  static thread_local std::vector<Variable::Type> bvalues;
  bvalues.resize(fixed_.size());
  for (size_t i = 0, j = 0; i < fixed_.size(); ++i) {
    if ( fixed_[i] ) { bvalues[i] = *fixed_[i]; }
    else { bvalues[i] = values[j++]; }
  }
  return std::visit(node_evaluate{bvalues}, data_);
}

double Correction::evaluate_unchecked_args(const detail::EvalArg* args, std::size_t nargs) const {
  std::size_t consumed = 0;
  return evaluate_args_node(data_, args, nargs, consumed, false);
}

double Correction::evaluate_args(const detail::EvalArg* args, std::size_t nargs) const {
  if ( nargs != inputs_.size() ) {
    throw std::invalid_argument("Incorrect number of inputs (got " + std::to_string(nargs)
          + ", expected " + std::to_string(inputs_.size()) + ": " + format_inputs(inputs_) + ")");
  }
  for (std::size_t i = 0; i < nargs; ++i) {
    inputs_[i].validate(args[i]);
  }
  std::size_t consumed = 0;
  double out = evaluate_args_node(data_, args, nargs, consumed);
  if ( consumed != nargs ) {
    throw std::runtime_error("Correction " + name_ + ": positional evaluation consumed only " + std::to_string(consumed)
        + " of " + std::to_string(nargs) + " arguments: the evaluation tree does not consume the inputs in their declared order");
  }
  return out;
}

double Correction::evaluate_args_node(const Content& node, const detail::EvalArg* args, std::size_t nargs, std::size_t& consumed, bool checked) const {
  auto requireArg = [&](const char* nodekind) -> const detail::EvalArg& {
    if ( checked && consumed >= nargs ) {
      throw std::runtime_error("Correction " + name_ + ": missing argument " + std::to_string(consumed)
            + " for the " + nodekind + " node in positional evaluation");
    }
    return args[consumed];
  };
  auto checkOrder = [&](std::size_t varIdx, const char* nodekind) {
    if ( !checked ) return;
    if ( varIdx != freeIndexAt(consumed) ) {
      throw std::runtime_error("Correction " + name_ + ": positional evaluation requires the evaluation tree to consume"
            " the inputs in their declared order, but the " + nodekind + " node for input " + std::to_string(varIdx)
            + " is reached at argument " + std::to_string(consumed));
    }
  };

  if ( const auto* cat = std::get_if<Category>(&node) ) {
    requireArg("category");
    checkOrder(cat->variableIdx_, "category");
    const Content* child = cat->childAt(args[consumed], consumed);
    ++consumed;
    return evaluate_args_node(*child, args, nargs, consumed, checked);
  }
  if ( const auto* bin = std::get_if<Binning>(&node) ) {
    requireArg("binning");
    checkOrder(bin->variableIdx_, "binning");
    const std::size_t binIdx = find_bin_idx(arg_as_number(args[consumed], consumed), bin->bins_, bin->flow_, bin->variableIdx_, "Binning");
    ++consumed;
    return evaluate_args_node(bin->contents_[binIdx], args, nargs, consumed, checked);
  }
  if ( const auto* mb = std::get_if<MultiBinning>(&node) ) {
    std::size_t idx = 0;
    for (std::size_t dim = 0; dim < mb->axes_.size(); ++dim) {
      const auto& axis = mb->axes_[dim];
      requireArg("multibinning");
      checkOrder(axis.variableIdx, "multibinning");
      const std::size_t localidx = find_bin_idx(arg_as_number(args[consumed], consumed), axis.bins, mb->flow_, axis.variableIdx, "MultiBinning");
      ++consumed;
      if ( localidx == mb->nbins(dim) ) { // find_bin_idx is indicating we need to return the default value
        return evaluate_args_node(mb->content_.back(), args, nargs, consumed, checked);
      }
      idx += localidx * axis.stride;
    }
    return evaluate_args_node(mb->content_[idx], args, nargs, consumed, checked);
  }
  if ( const auto* value = std::get_if<double>(&node) ) {
    return *value;
  }
  throw std::runtime_error("Correction " + name_ + ": positional evaluation only supports category, binning, multibinning"
        " and constant nodes (use evaluate(values) for corrections containing formulas, transforms, hashprng or lwtnn nodes)");
}

size_t Correction::firstFreeIndex() const {
  if ( fixed_.empty() ) {
    if ( inputs_.empty() ) { throw std::runtime_error("Correction " + name_ + " has no inputs to bind"); }
    return 0;
  }
  for (size_t i = 0; i < fixed_.size(); ++i) {
    if ( ! fixed_[i] ) { return i; }
  }
  throw std::runtime_error("Correction " + name_ + " has no free inputs left to bind");
}

size_t Correction::lastFreeIndex() const {
  if ( fixed_.empty() ) {
    if ( inputs_.empty() ) { throw std::runtime_error("Correction " + name_ + " has no inputs to bind"); }
    return inputs_.size() - 1;
  }
  for (size_t i = fixed_.size(); i-- > 0; ) {
    if ( ! fixed_[i] ) { return i; }
  }
  throw std::runtime_error("Correction " + name_ + " has no free inputs left to bind");
}

std::vector<std::optional<Variable::Type>> Correction::boundSlots() const {
  return fixed_.empty() ? std::vector<std::optional<Variable::Type>>(inputs_.size()) : fixed_;
}

Content Correction::pruneContent(const Content& node, size_t targetIdx, const Variable::Type& value) {
  // resolving a category or binning on the bound input: return a copy of the descendant node
  if ( const auto* cat = std::get_if<Category>(&node) ) {
    if ( cat->variableIdx_ == targetIdx ) { return Content(*cat->childAt(value)); }
    Category out = *cat;
    for (auto& kv : std::get<Category::StrMap>(out.map_)) {
      kv.second = pruneContent(kv.second, targetIdx, value);
    }
    for (auto& kv : std::get<Category::IntMap>(out.map_)) {
      kv.second = pruneContent(kv.second, targetIdx, value);
    }
    if ( out.default_ ) {
      out.default_ = std::make_shared<const Content>(pruneContent(*out.default_, targetIdx, value));
    }
    return out;
  }
  if ( const auto* bin = std::get_if<Binning>(&node) ) {
    if ( bin->variableIdx_ == targetIdx ) { return Content(*bin->childAt(value)); }
    Binning out = *bin;
    for (auto& child : out.contents_) {
      child = pruneContent(child, targetIdx, value);
    }
    return out;
  }
  if ( const auto* mb = std::get_if<MultiBinning>(&node) ) {
    for (const auto& axis : mb->axes_) {
      if ( axis.variableIdx == targetIdx ) {
        throw std::runtime_error("bind/rbind cannot fix an input of a MultiBinning node");
      }
    }
    MultiBinning out = *mb;
    for (auto& child : out.content_) {
      child = pruneContent(child, targetIdx, value);
    }
    return out;
  }
  if ( const auto* tr = std::get_if<Transform>(&node) ) {
    if ( tr->variableIdx_ == targetIdx ) {
      throw std::runtime_error("bind/rbind cannot fix an input rewritten by a Transform node");
    }
    Transform out = *tr;
    out.rule_ = std::make_shared<const Content>(pruneContent(*tr->rule_, targetIdx, value));
    out.content_ = std::make_shared<const Content>(pruneContent(*tr->content_, targetIdx, value));
    return out;
  }
  if ( const auto* fr = std::get_if<FormulaRef>(&node) ) {
    if ( ast_uses_input(fr->formula().ast(), targetIdx) ) {
      throw std::runtime_error("bind/rbind cannot fix an input used by a FormulaRef node");
    }
    return node;
  }
  if ( const auto* f = std::get_if<Formula>(&node) ) {
    if ( ast_uses_input(f->ast(), targetIdx) ) {
      throw std::runtime_error("bind/rbind cannot fix an input used by a Formula node");
    }
    return node;
  }
  if ( const auto* hp = std::get_if<HashPRNG>(&node) ) {
    for (size_t idx : hp->variablesIdx_) {
      if ( idx == targetIdx ) {
        throw std::runtime_error("bind/rbind cannot fix an input used by a HashPRNG node");
      }
    }
    return node;
  }
  if ( std::get_if<LWTNN>(&node) ) {
    // the inputs used by the network are not introspectable, so be conservative
    throw std::runtime_error("bind/rbind cannot fix an input of a correction containing a LWTNN node");
  }
  // constant value: consumes no inputs, nothing to prune
  return node;
}

const Correction* Correction::bind(const Variable::Type& value) const {
  const size_t idx = firstFreeIndex();
  fullInputs_.at(idx).validate(value);
  const Content* child = nullptr;
  if ( const auto* cat = std::get_if<Category>(&data_) ) {
    if ( cat->variableIdx_ != idx ) {
      throw std::runtime_error("Correction::bind(" + value_to_string(value) + "): the first node of " + name_ + " is not a category on the first input");
    }
    child = cat->childAt(value);
  } else if ( const auto* bin = std::get_if<Binning>(&data_) ) {
    if ( bin->variableIdx_ != idx ) {
      throw std::runtime_error("Correction::bind(" + value_to_string(value) + "): the first node of " + name_ + " is not a binning on the first input");
    }
    child = bin->childAt(value);
  } else {
    throw std::runtime_error("Correction::bind(" + value_to_string(value) + "): the first node of " + name_ + " is not a category or binning");
  }
  std::lock_guard<std::mutex> lock(bindMutex_);
  auto it = bindCache_.find(value);
  if ( it != bindCache_.end() ) { return it->second.get(); }
  auto fixed = boundSlots();
  fixed[idx] = value;
  // the descendant node is copied, so the returned correction is self-contained;
  // it is allocated once per distinct value and then cached inside this correction
  Ref out(new Correction(*this, std::move(fixed), Content(*child)));
  const Correction* ptr = out.get();
  bindCache_.emplace(value, std::move(out));
  return ptr;
}

Correction::Ref Correction::rbind(const Variable::Type& value) const {
  const size_t idx = lastFreeIndex();
  fullInputs_.at(idx).validate(value);
  Content data = pruneContent(data_, idx, value);
  auto fixed = boundSlots();
  fixed[idx] = value;
  // unlike bind, the evaluation tree has to be rebuilt with the last node resolved in all branches,
  // so each call creates a new correction
  return Ref(new Correction(*this, std::move(fixed), std::move(data)));
}

void Correction::assert_args(const detail::EvalArg* args, std::size_t nargs) const {
  if ( nargs % 2 != 0 || nargs / 2 != inputs_.size() ) {
    throw std::runtime_error("Correction " + name_ + ": assertArgs got " + std::to_string(nargs / 2)
        + " input(s) (" + format_args(args, nargs) + "), but the correction has " + std::to_string(inputs_.size())
        + " (" + format_inputs(inputs_) + ")");
  }
  for (size_t i = 0; i < inputs_.size(); ++i) {
    const auto& name = args[2 * i];
    const auto& type = args[2 * i + 1];
    const auto& input = inputs_[i];
    if ( name.kind != detail::EvalArg::Kind::String ) {
      throw std::runtime_error("Correction " + name_ + ": assertArgs name for input " + std::to_string(i) + " is not a string");
    }
    if ( name.as_str != input.name() ) {
      throw std::runtime_error("Correction " + name_ + ": input " + std::to_string(i) + " is named '"
          + input.name() + "', not '" + std::string(name.as_str) + "'");
    }
    Variable::VarType expected;
    switch ( type.kind == detail::EvalArg::Kind::Integer ? char(type.as_int) : '\0' ) {
      case 'D': case 'd': expected = Variable::VarType::real; break;
      case 'I': case 'i': expected = Variable::VarType::integer; break;
      case 'S': case 's': expected = Variable::VarType::string; break;
      default:
        throw std::runtime_error("Correction " + name_ + ": assertArgs got an invalid type code for input "
            + std::to_string(i) + " ('" + input.name() + "'), expected 'D', 'I' or 'S'");
    }
    if ( input.type() != expected ) {
      const char* expectedStr = expected == Variable::VarType::real ? "real"
          : (expected == Variable::VarType::integer ? "int" : "string");
      throw std::runtime_error("Correction " + name_ + ": input " + std::to_string(i) + " ('" + input.name()
          + "') has type " + input.typeStr() + ", not " + expectedStr
          + " ('" + std::string(1, char(type.as_int)) + "')");
    }
  }
}

CompoundCorrection::CompoundCorrection(const JSONObject& json, const CorrectionSet& context) :
  name_(json.getRequired<const char *>("name")),
  description_(json.getOptional<const char*>("description").value_or("")),
  output_(json.getRequired<rapidjson::Value::ConstObject>("output"))
{
  if ( output_.type() != Variable::VarType::real ) { throw std::runtime_error("Outputs can only be real-valued"); }
  for (const auto& item : json.getRequired<rapidjson::Value::ConstArray>("inputs")) {
    if ( ! item.IsObject() ) { throw std::runtime_error("invalid inputs item type"); }
    inputs_.emplace_back(item.GetObject());
  }
  for (const auto& item : json.getRequired<rapidjson::Value::ConstArray>("inputs_update")) {
    if ( ! item.IsString() ) { throw std::runtime_error("invalid inputs_update item type"); }
    size_t idx = input_index(item.GetString());
    if ( inputs_[idx].type() != Variable::VarType::real ) {
      throw std::runtime_error("CompoundCorrection updatable inputs must be real-valued");
    }
    inputs_update_.emplace_back(idx);
  }

  const auto& op = json.getRequired<std::string_view>("input_op");
  if ( op == "+" ) { input_op_ = UpdateOp::Add; }
  else if ( op == "*" ) { input_op_ = UpdateOp::Multiply; }
  else if ( op == "/" ) { input_op_ = UpdateOp::Divide; }
  else { throw std::runtime_error("Invalid CompoundCorrection input update op"); }

  const auto& out_op = json.getRequired<std::string_view>("output_op");
  if ( out_op == "+" ) { output_op_ = UpdateOp::Add; }
  else if ( out_op == "*" ) { output_op_ = UpdateOp::Multiply; }
  else if ( out_op == "/" ) { output_op_ = UpdateOp::Divide; }
  else if ( out_op == "last" ) { output_op_ = UpdateOp::Last; }
  else { throw std::runtime_error("Invalid CompoundCorrection output update op"); }

  for (const auto& item : json.getRequired<rapidjson::Value::ConstArray>("stack")) {
    if ( ! item.IsString() ) { throw std::runtime_error("Invalid type"); }
    Correction::Ref corr;
    try {
      corr = context.at(item.GetString());
    } catch (std::out_of_range& ex) {
      throw std::runtime_error("CompoundCorrection constituent "
          + std::string(item.GetString()) + " not found in the CorrectionSet");
    }
    std::vector<size_t> inmap;
    for (const auto& input : corr->inputs()) {
      inmap.push_back(input_index(input.name()));
    }
    stack_.emplace_back(std::move(inmap), corr);
  }
}

size_t CompoundCorrection::input_index(const std::string_view name) const {
  return detail::find_input_index(name, inputs_);
}

double CompoundCorrection::evaluate(const std::vector<Variable::Type>& values) const {
  if ( values.size() != inputs_.size() ) {
    throw std::invalid_argument("Incorrect number of inputs (got " + std::to_string(values.size())
          + ", expected " + std::to_string(inputs_.size()) + ": " + format_inputs(inputs_) + ")");
  }
  for (size_t i=0; i < inputs_.size(); ++i) {
    inputs_[i].validate(values[i]);
  }
  return evaluate_unchecked(values);
}

double CompoundCorrection::evaluate_unchecked_args(const detail::EvalArg* args, std::size_t nargs) const {
  // per-thread scratch: convert the positional arguments once, then reuse the vector path
  static thread_local std::vector<Variable::Type> avalues;
  avalues.clear();
  avalues.reserve(nargs);
  for (std::size_t i = 0; i < nargs; ++i) avalues.push_back(detail::toVariableType(args[i]));
  return evaluate_unchecked(avalues);
}
double CompoundCorrection::evaluate_unchecked(const std::vector<Variable::Type>& values) const {
  // Per-thread scratch storage. This call site is not re-entrant so we
  // can use a simpler implementation than for TransformScratch
  static thread_local std::vector<Variable::Type> ivalues;
  static thread_local std::vector<Variable::Type> cvalues;

  ivalues = values;
  cvalues.reserve(values.size());

  double out = 0.;
  double sf = 0.;
  bool start{true};
  for(const auto& [inmap, corr] : stack_) {
    cvalues.clear();
    for(size_t pos : inmap) cvalues.push_back(ivalues[pos]);
    sf = corr->evaluate_unchecked(cvalues);
    for(size_t pos : inputs_update_) {
      switch ( input_op_ ) {
        case UpdateOp::Add: std::get<double>(ivalues[pos]) += sf; break;
        case UpdateOp::Multiply: std::get<double>(ivalues[pos]) *= sf; break;
        case UpdateOp::Divide: std::get<double>(ivalues[pos]) /= sf; break;
        case UpdateOp::Last: throw std::logic_error("Illegal update op");
      }
    }
    if ( start ) { out = sf; start = false; }
    else {
      switch ( output_op_ ) {
        case UpdateOp::Add: out += sf; break;
        case UpdateOp::Multiply: out *= sf; break;
        case UpdateOp::Divide: out /= sf; break;
        case UpdateOp::Last: out = sf;
      }
    }
  }
  return out;
}

std::unique_ptr<CorrectionSet> CorrectionSet::from_file(const std::string& fn) {
  rapidjson::Document json;
  FILE* fp = fopen(fn.c_str(), "rb");
  if ( fp == nullptr ) {
    throw std::runtime_error("Failed to open file: " + fn);
  }
  constexpr unsigned char magicref[2] = {0x1f, 0x8b};
  unsigned char magic[2];
  if (fread(magic, sizeof *magic, 2, fp) != 2) {
    fclose(fp);
    throw std::runtime_error("Failed to read file magic: " + fn);
  }
  rewind(fp);
  char readBuffer[65536];
  rapidjson::ParseResult ok;
  if (memcmp(magic, magicref, sizeof(magic)) == 0) {
    fclose(fp);
#ifdef WITH_ZLIB
    gzFile_s* fpz = gzopen(fn.c_str(), "r");
    if ( fpz == nullptr ) {
      throw std::runtime_error("Failed to open gzip-compressed file: " + fn);
    }
    rapidjson::GzFileReadStream is(fpz, readBuffer, sizeof(readBuffer));
    ok = json.ParseStream<rapidjson::kParseNanAndInfFlag>(is);
    gzclose(fpz);
#else
    throw std::runtime_error("Gzip-compressed JSON files are only supported if ZLIB is found when the package is built");
#endif
  } else {
    rapidjson::FileReadStream is(fp, readBuffer, sizeof(readBuffer));
    ok = json.ParseStream<rapidjson::kParseNanAndInfFlag>(is);
    fclose(fp);
  }
  if (!ok) { throw_parse_error(ok); }
  if ( ! json.IsObject() ) { throw std::runtime_error("Expected CorrectionSet object"); }
  return std::make_unique<CorrectionSet>(json);
}

std::unique_ptr<CorrectionSet> CorrectionSet::from_string(const char * data) {
  return std::make_unique<CorrectionSet>(parse_json_object(data, "CorrectionSet"));
}

CorrectionSet::CorrectionSet(const JSONObject& json) {
  schema_version_ = json.getRequired<int>("schema_version");
  if ( schema_version_ > evaluator_version ) {
    throw std::runtime_error("Evaluator is designed for schema v" + std::to_string(evaluator_version) + " and is not forward-compatible");
  }
  else if ( schema_version_ < evaluator_version ) {
    throw std::runtime_error("Evaluator is designed for schema v" + std::to_string(evaluator_version) + " and is not backward-compatible");
  }
  description_ = json.getOptional<const char*>("description").value_or("");
  for (const auto& item : json.getRequired<rapidjson::Value::ConstArray>("corrections")) {
    if ( ! item.IsObject() ) { throw std::runtime_error("Expected Correction object"); }
    auto corr = std::make_shared<Correction>(item.GetObject());
    if ( corrections_.find(corr->name()) != corrections_.end() ) {
      throw std::runtime_error("Duplicate Correction name: " + corr->name());
    }
    corrections_[corr->name()] = corr;
  }
  if (auto items = json.getOptional<rapidjson::Value::ConstArray>("compound_corrections")) {
    for (const auto& item : *items) {
      if ( ! item.IsObject() ) { throw std::runtime_error("Expected CompoundCorrection object"); }
      auto corr = std::make_shared<CompoundCorrection>(item.GetObject(), *this);
      if ( compoundcorrections_.find(corr->name()) != compoundcorrections_.end() ) {
        throw std::runtime_error("Duplicate CompoundCorrection name: " + corr->name());
      }
      compoundcorrections_[corr->name()] = corr;
    }
  }
}

bool CorrectionSet::validate() {
  // TODO: validate with https://rapidjson.org/md_doc_schema.html
  return true;
}
