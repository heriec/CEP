use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::PathBuf;


fn get_path(cache_dir: &str, filename: &str) -> String {
    let buf: PathBuf = [cache_dir, filename].iter().collect();
    buf.as_path().to_str().unwrap().to_string()
}

pub fn save<T: serde::Serialize>(cache_dir: &str, filename: &str, data: &T) {
    let path = get_path(cache_dir, filename);
    let file = File::create(path).unwrap();
    let mut writer = BufWriter::new(file);
    bincode::serialize_into(&mut writer, data).unwrap();
}

pub fn load<T: serde::de::DeserializeOwned>(cache_dir: &str, filename: &str) -> T {
    let path = get_path(cache_dir, filename);
    let file = File::open(path).unwrap();
    let reader = BufReader::new(file);
    bincode::deserialize_from(reader).unwrap()
}
