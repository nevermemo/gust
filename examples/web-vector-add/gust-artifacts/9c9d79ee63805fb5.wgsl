@binding(0) @group(0) var<storage, read> a_0 : array<u32>;

@binding(1) @group(0) var<storage, read> b_0 : array<u32>;

@binding(2) @group(0) var<storage, read_write> _gust_out0_0 : array<u32>;

@binding(3) @group(0) var<storage, read_write> _gust_out1_0 : array<f32>;

fn _gust_div_0( a_1 : u32,  b_1 : u32) -> u32
{
    var _S1 : u32 = a_1 / b_1;
    return _S1;
}

fn _gust_rem_0( a_2 : u32,  b_2 : u32) -> u32
{
    var _S2 : u32 = a_2 % b_2;
    return _S2;
}

struct Tuple_0
{
     value0_0 : u32,
     value1_0 : f32,
};

fn quotient_remainder_0( a_3 : u32,  b_3 : u32) -> Tuple_0
{
    var _S3 : u32 = _gust_div_0(a_3, b_3);
    var _S4 : u32 = _gust_rem_0(a_3, b_3);
    var _S5 : Tuple_0 = Tuple_0( _S3, f32(_S4) );
    return _S5;
}

@compute
@workgroup_size(256, 1, 1)
fn gpu_quotient_remainder_map_kernel(@builtin(global_invocation_id) _gust_gid_0 : vec3<u32>)
{
    var _S6 : vec2<u32> = vec2<u32>(arrayLength(&a_0), 4);
    var _S7 : u32 = _S6.x;
    var _S8 : vec2<u32> = vec2<u32>(arrayLength(&b_0), 4);
    var _S9 : u32 = _S8.x;
    var _S10 : vec2<u32> = vec2<u32>(arrayLength(&_gust_out0_0), 4);
    var _gpu_len_gust_out0_0 : u32 = _S10.x;
    var _S11 : vec2<u32> = vec2<u32>(arrayLength(&_gust_out1_0), 4);
    var _gust_rounds_0 : u32 = _gpu_len_gust_out0_0 / u32(16776960) + select(u32(0), u32(1), (_gpu_len_gust_out0_0 % u32(16776960)) != u32(0));
    var _gust_round_0 : u32 = u32(0);
    loop
    {
        if((_gust_round_0 < _gust_rounds_0))
        {
        }
        else
        {
            break;
        }
        var _gust_j_0 : u32 = _gust_gid_0.x + _gust_round_0 * u32(16776960);
        if((_gust_j_0 < _gpu_len_gust_out0_0))
        {
            var _gust_i0_0 : u32;
            if(_S7 == u32(1))
            {
                _gust_i0_0 = u32(0);
            }
            else
            {
                _gust_i0_0 = _gust_j_0;
            }
            var _gust_i1_0 : u32;
            if(_S9 == u32(1))
            {
                _gust_i1_0 = u32(0);
            }
            else
            {
                _gust_i1_0 = _gust_j_0;
            }
            var _gust_tuple_6_0 : Tuple_0 = quotient_remainder_0(a_0[_gust_i0_0], b_0[_gust_i1_0]);
            _gust_out0_0[_gust_j_0] = _gust_tuple_6_0.value0_0;
            _gust_out1_0[_gust_j_0] = _gust_tuple_6_0.value1_0;
        }
        _gust_round_0 = _gust_round_0 + u32(1);
    }
    return;
}

