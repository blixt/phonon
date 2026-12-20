;; [256,64] interleaved f64 weights (131072 bytes), then one 64-value
;; f64 input and a 256-value f32 result. Preserve the JS summation order
;; and precision, rounding only the final values to float32.
(module
  (memory (export "memory") 3)
  (func (export "project")
    (local $o i32) (local $w i32) (local $i i32)
    (local $a v128) (local $b v128) (local $c v128) (local $d v128) (local $x v128)
    (loop $outputs
      (local.set $a (v128.const f64x2 0 0))
      (local.set $b (local.get $a))
      (local.set $c (local.get $a))
      (local.set $d (local.get $a))
      (local.set $i (i32.const 0))
      (loop $inputs
        (local.set $x (v128.load64_splat offset=131072 (local.get $i)))
        (local.set $a (f64x2.add (local.get $a) (f64x2.mul (local.get $x) (v128.load (local.get $w)))))
        (local.set $b (f64x2.add (local.get $b) (f64x2.mul (local.get $x) (v128.load offset=16 (local.get $w)))))
        (local.set $c (f64x2.add (local.get $c) (f64x2.mul (local.get $x) (v128.load offset=32 (local.get $w)))))
        (local.set $d (f64x2.add (local.get $d) (f64x2.mul (local.get $x) (v128.load offset=48 (local.get $w)))))
        (local.set $w (i32.add (local.get $w) (i32.const 64)))
        (br_if $inputs (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 8))) (i32.const 512))))
      (v128.store64_lane offset=131584 0 (local.get $o) (f32x4.demote_f64x2_zero (local.get $a)))
      (v128.store64_lane offset=131592 0 (local.get $o) (f32x4.demote_f64x2_zero (local.get $b)))
      (v128.store64_lane offset=131600 0 (local.get $o) (f32x4.demote_f64x2_zero (local.get $c)))
      (v128.store64_lane offset=131608 0 (local.get $o) (f32x4.demote_f64x2_zero (local.get $d)))
      (br_if $outputs (i32.lt_u (local.tee $o (i32.add (local.get $o) (i32.const 32))) (i32.const 1024))))))
