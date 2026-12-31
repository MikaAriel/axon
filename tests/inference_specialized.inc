// Included by inference_cuda_test.cpp for both the mock and hardware runs.
// Keep the output guards, every input change, and full result consumption
// outside timing. A replay of the previous request must fail these checks.
void specialized_rows_test() {
    const Options options{.device=0,.replay=true,.flags=specialized_rows | compact_pointwise | warp_rows};
    auto compare=[&](const Model& m, std::string_view label, std::size_t scratch, unsigned passes) {
        auto baseline=make_cuda(m,{.device=0});
        auto plan=make_cuda(m,options);
        check(plan->diagnostics().contains(label));
        check(plan->arena_bytes()==scratch);
        const auto count=m.shapes.back().size();
        constexpr float guard=-1234567.f;
        std::vector<float> input(m.shapes.front().size()),expected(count),output(count+2,guard);
        for (unsigned pass=0; pass<passes; ++pass) {
            for (std::size_t i=0; i<input.size(); ++i)
                input[i]=float(int((i*7+pass*11)%101)-50)*.125f;
            input.back()=float(pass)+1;
            if (pass==0) input.front()=-0.f;
            if (pass==1) input.front()=std::numeric_limits<float>::quiet_NaN();
            if (pass==2) input.back()=std::numeric_limits<float>::infinity();
            if (pass==3) std::fill_n(input.begin(),m.shapes.front().cols,0x1p+100f);
            std::fill(output.begin()+1,output.end()-1,guard);
            // Each run stages a new pageable input through the plan's owned
            // pinned endpoint. Never assume ordering with the default stream.
            baseline->run(input,expected);
            plan->run(input,std::span(output).subspan(1,count));
            check(output.front()==guard && output.back()==guard);
            for (std::size_t i=0; i<count; ++i) {
                const float value=output[i+1];
                check(std::isnan(expected[i]) ? std::isnan(value) :
                      std::bit_cast<unsigned>(expected[i])==std::bit_cast<unsigned>(value));
            }
        }
        check(plan->diagnostics().contains("\"replay_calls\":"+std::to_string(passes-1)+","));
    };

    for (const auto op : {AXON_OP_SUM,AXON_OP_SOFTMAX,AXON_OP_LAYER_NORM}) {
        for (const std::size_t cols : {1,6,7,8,9}) {
            const std::size_t rows=cols==1 ? 1 : 17; // partial final warp and block
            const bool norm=op==AXON_OP_LAYER_NORM;
            Model m;
            m.shapes={{rows,cols}};
            if (norm) {
                m.shapes.insert(m.shapes.end(),2,Shape{1,cols});
                m.weights.assign(2,std::vector<float>(cols));
                for (std::size_t j=0; j<cols; ++j) {
                    m.weights[0][j]=1+j*.125f;
                    m.weights[1][j]=-float(j)*.25f;
                }
            }
            m.shapes.push_back({rows,op==AXON_OP_SUM ? 1u : cols});
            m.nodes={{unsigned(op),1,0,norm ? 1u : none,norm ? 2u : none,1e-5,1}};
            compare(m,cols<=8 ? "\"subwarp_" : "\"warp_",0,5);
        }
    }

    // A non-power-of-two width and a partial CTA. Keep the intermediate
    // when the original bias result also feeds a later add.
    const Shape s{17,19};
    Model bias;
    bias.shapes={s,{1,s.cols},s,s};
    bias.weights={std::vector<float>(s.cols,.25f)};
    bias.nodes={{AXON_OP_ADD_BIAS,1,0,1,none,1e-5,1},
                {AXON_OP_SILU,1,2,none,none,1e-5,1}};
    compare(bias,"\"bias_silu\"",0,5);
    bias.shapes.push_back(s);
    bias.nodes.push_back({AXON_OP_ADD,1,2,3,none,1e-5,1});
    compare(bias,"\"compact_add_bias\",\"compact_silu\"",2*s.size()*sizeof(float),5);

    // Six repetitions start on different RHS phases (5 source rows, 2
    // rows per group, 3 RHS rows). Exercise scalar and vector broadcasts.
    for (const auto op : {AXON_OP_BROADCAST_MUL,AXON_OP_BROADCAST_ADD}) {
        const std::size_t n=op==AXON_OP_BROADCAST_MUL ? 33 : 129;
        const std::size_t width=op==AXON_OP_BROADCAST_MUL ? 1 : n;
        const Shape expanded{30,n};
        Model m;
        m.shapes={{5,n},{3,width},expanded,expanded};
        m.weights={std::vector<float>(3*width)};
        for (std::size_t j=0; j<3*width; ++j) m.weights[0][j]=float(j%31+1)/8;
        m.nodes={{AXON_OP_REPEAT_ROWS,6,0,none,none,1e-5,1},
                 {unsigned(op),2,2,1,none,1e-5,1}};
        compare(m,"\"fused_repeats\":1",0,64);
        m.shapes.push_back(expanded);
        m.nodes.push_back({AXON_OP_ADD,1,2,3,none,1e-5,1});
        compare(m,"\"repeat_rows_grid\",\"broadcast_",2*expanded.size()*sizeof(float),5);
        m.nodes[1].batches=4; // 30 rows cannot be divided into groups of 4 x 3
        try {
            (void)make_cuda(m,options);
            check(false);
        } catch (const axon::NumericError& e) { check(e.status==AXON_BAD_LAYOUT); }
    }
    // Two edges into the same consumer still require the expanded binding.
    Model shared;
    shared.shapes={{5,32},{10,32},{10,32}};
    shared.nodes={{AXON_OP_REPEAT_ROWS,2,0,none,none,1e-5,1},
                  {AXON_OP_BROADCAST_ADD,1,1,1,none,1e-5,1}};
    compare(shared,"\"fused_repeats\":0",10*32*sizeof(float),5);
}

#ifdef AXON_INFERENCE_MOCK
void specialized_contracts() {
    axon::RuntimeOptions options;
    options.numeric_only=true;
    options.calibration_budget_bytes=0;
    axon::Runtime runtime(options);
    runtime.initialize();
    auto ctx=runtime.arrays({.device=0,.optimization_flags=specialized_rows});
    constexpr std::size_t cols=33;
    auto in=ctx.device_zeros({nullptr,0,3,cols,cols,32,0,0,1});
    auto rhs=ctx.device_zeros({nullptr,0,1,cols,cols,32,0,0,1});
    auto storage=ctx.device_zeros({nullptr,0,8,cols,cols,32,0,0,1});
    auto out=storage.rows(1,6);
    const axon::Array inputs[]{in,rhs};
    const axon::OperatorNode nodes[]{{AXON_OP_REPEAT_ROWS,2,0,none,none,1e-5,1},
                                      {AXON_OP_BROADCAST_ADD,1,2,1,none,1e-5,1}};
    auto reject=[](int code,auto operation) {
        try { operation(); check(false); }
        catch (const axon::NumericError& e) { check(e.status==code); }
    };
    const auto generation=storage.generation();
    reject(AXON_ALIAS,[&]{ (void)ctx.prepare_operators(nodes,inputs,in); });
    reject(AXON_BAD_LAYOUT,[&]{ (void)ctx.prepare_operators(nodes,inputs,out,false,1u<<31); });
    reject(AXON_BAD_LAYOUT,[&]{
        auto short_output=out.rows(0,5);
        (void)ctx.prepare_operators(nodes,inputs,short_output);
    });
    auto plan=ctx.prepare_operators(nodes,inputs,out,true);
    check(plan.intermediate_bytes()==0);
    check(plan.diagnostics().contains("\"fused_repeats\":1"));
    reject(AXON_NUMERIC_UNAVAILABLE,[&]{ plan.execute_replay(); });
    {
        auto lease=storage.try_read();
        check(bool(lease));
        reject(AXON_NUMERIC_BUSY,[&]{ plan.execute(); });
    }
    check(storage.generation()==generation);
    std::vector<float> values(3*cols), bias(cols), result(8*cols);
    auto readback=ctx.borrow_host(result,cols);
    for (unsigned pass=0; pass<4; ++pass) {
        for (std::size_t i=0; i<values.size(); ++i) values[i]=float(i+pass);
        for (std::size_t j=0; j<cols; ++j) bias[j]=float(j+2*pass);
        ctx.copy(ctx.borrow_host(values,cols),in);
        ctx.copy(ctx.borrow_host(bias,cols),rhs);
        if (pass) plan.execute_replay();
        else plan.execute();
        ctx.to_host(storage,readback);
        check(storage.generation()==generation+pass+1);
        for (std::size_t i=0; i<result.size(); ++i)
            check(result[i]==(i<cols || i>=7*cols ? 0.f : values[(i-cols)%values.size()]+bias[i%cols]));
    }
}
#endif
