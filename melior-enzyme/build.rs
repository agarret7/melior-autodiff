// Passes on what `enzyme-mlir-sys` reports about the Enzyme it built, so it's available to this
// crate's code and tests through `env!`.
fn main() {
    for (key, var) in [
        // `ods::enzyme` generates the dialect's ops from its TableGen definitions here.
        ("DIALECT_DIR", "ENZYME_DIALECT_DIR"),
        // The FileCheck tests run the FileCheck from this LLVM.
        ("LLVM_PREFIX", "LLVM_PREFIX"),
        // A test checks that every pass constructor Enzyme generates is wrapped.
        ("PASS_CONSTRUCTORS", "ENZYME_PASS_CONSTRUCTORS"),
    ] {
        let value = std::env::var(format!("DEP_MLIRCAPIENZYME_{key}"))
            .unwrap_or_else(|_| panic!("enzyme-mlir-sys didn't report {key}"));
        println!("cargo:rustc-env={var}={value}");
    }
}
