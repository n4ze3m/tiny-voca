"""Bound the temporary score matrices of frame-level attention in an ONNX export."""

from onnx import TensorProto, checker, helper, load, save


def _tiles(query, key, value, output, width, heads, head_width):
    # Q is [1, heads, frames, head_width]. Pad the last tile so all scan
    # outputs have the same shape, then crop the padded queries away.
    def name(suffix):
        return output + "/" + suffix

    def constant(suffix, data, dtype=TensorProto.INT64):
        shape = [len(data)] if isinstance(data, list) else []
        tensor = helper.make_tensor(suffix, dtype, shape, data if shape else [data])
        return helper.make_node("Constant", [], [name(suffix)], value=tensor)

    def op(kind, inputs, suffix, **kwargs):
        return helper.make_node(kind, inputs, [name(suffix)], **kwargs)

    body = helper.make_graph([
        op("Identity", ["condition"], "continue"),
        op("Mul", ["iteration", name("width")], "start"),
        op("Add", [name("start"), name("width")], "stop"),
        op("Unsqueeze", [name("start"), name("axis0")], "starts"),
        op("Unsqueeze", [name("stop"), name("axis0")], "ends"),
        op("Slice", [name("padded"), name("starts"), name("ends"), name("axis2")], "rows"),
        op("MatMul", [name("rows"), key], "scores"),
        op("Softmax", [name("scores")], "probabilities", axis=-1),
        op("MatMul", [name("probabilities"), value], "tile"),
    ], name("body"), [
        helper.make_tensor_value_info("iteration", TensorProto.INT64, []),
        helper.make_tensor_value_info("condition", TensorProto.BOOL, []),
    ], [
        helper.make_tensor_value_info(name("continue"), TensorProto.BOOL, []),
        helper.make_tensor_value_info(name("tile"), TensorProto.FLOAT, [1, heads, width, head_width]),
    ])
    return [
        constant("width", width), constant("axis0", [0]), constant("axis2", [2]),
        constant("dim", 2), constant("one", 1), constant("cond", True, TensorProto.BOOL),
        constant("pads", [0, 0, 0, 0, 0, 0, width - 1, 0]),
        constant("flatten", [1, heads, -1, head_width]),
        op("Shape", [query], "shape"),
        op("Gather", [name("shape"), name("dim")], "length"),
        op("Sub", [name("length"), name("one")], "last"),
        op("Div", [name("last"), name("width")], "last_block"),
        op("Add", [name("last_block"), name("one")], "count"),
        op("Pad", [query, name("pads")], "padded"),
        op("Loop", [name("count"), name("cond")], "scan", body=body),
        op("Transpose", [name("scan")], "ordered", perm=[1, 2, 0, 3, 4]),
        op("Reshape", [name("ordered"), name("flatten")], "joined"),
        op("Unsqueeze", [name("length"), name("axis0")], "end"),
        helper.make_node("Slice", [name("joined"), name("axis0"), name("end"), name("axis2")], [output]),
    ]


def tile_attention(path, config, width):
    """Replace the optimized export's unmasked score, softmax and value products.

    Only the frame stacks need tiling. Check the exported pattern before
    rewriting it so an exporter change cannot silently alter the attention.
    """
    model = load(path)
    graph = model.graph
    producers = {out: node for node in graph.node for out in node.output}
    consumers = {}
    for node in graph.node:
        for inp in node.input:
            consumers.setdefault(inp, []).append(node)
    replacements = {}
    removed = set()
    for node in graph.node:
        if node.op_type != "Softmax" or not node.name.startswith(("/prosody_stack/", "/acoustic_stack/")):
            continue
        scores = producers[node.input[0]]
        users = consumers[node.output[0]]
        if (scores.op_type != "MatMul" or len(consumers[node.input[0]]) != 1 or len(users) != 1
                or users[0].op_type != "MatMul" or users[0].input[0] != node.output[0]
                or any(a.name == "axis" and a.i not in (-1, 3) for a in node.attribute)):
            raise ValueError("Unexpected frame attention graph")
        result = users[0]
        removed.update((scores.name, node.name))
        replacements[result.name] = _tiles(*scores.input, result.input[1], result.output[0],
                                           width, config.heads, config.channels // config.heads)
    if len(replacements) != config.prosody_layers + config.acoustic_layers:
        raise ValueError("Could not find all frame attention layers")
    nodes = [n for node in graph.node if node.name not in removed for n in replacements.get(node.name, [node])]
    del graph.node[:]
    graph.node.extend(nodes)
    checker.check_model(model)
    save(model, path)
