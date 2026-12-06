// Prints, for each importer kernel of `share-kernels`, `key <name> <16 hex digits>` (the content key of the kernel's entry
// point and Slang source) and `files <name> <file>,<file>` (the files of its line table). `cargo xtask check-share` reads
// both: the keys across edits of the shared file (R5), the file table to see that the shared file is in it (R4).

use gust::KernelDescriptor;
use gust::artifact::content_key;

fn show(name: &str, descriptor: &KernelDescriptor) {
    let key = content_key(descriptor.entry_point, descriptor.slang_source);
    println!("key {name} {key:016x}");
    println!("files {name} {}", descriptor.source_files().files.join(","));
}

fn main() {
    show("alpha", &share_kernels::alpha::alpha::step::DESCRIPTOR);
    show("beta", &share_kernels::beta::beta::energy::DESCRIPTOR);
}
