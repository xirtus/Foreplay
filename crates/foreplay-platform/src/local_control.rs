//! Bounded, loopback-only command and datagram transport for desktop tools.

use std::{
    collections::VecDeque,
    io,
    sync::mpsc::SyncSender,
    time::Duration,
};
#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, TcpListener, TcpStream, UdpSocket},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
    },
    thread::{self, JoinHandle},
};

#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
const MAX_LINE: u64 = 65_536;
const TIMEOUT: Duration = Duration::from_secs(2);
#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
const DATAGRAM_CAPACITY: usize = 256;
pub const MAX_LOCAL_DATAGRAM_BYTES: usize = 4096;
#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
type DatagramQueue = Arc<Mutex<VecDeque<Vec<u8>>>>;

#[cfg(any(test, target_arch = "wasm32", target_os = "hermit"))]
fn unsupported_local_control_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "local_control loopback sockets are unsupported on wasm32 and hermit targets",
    )
}

#[derive(Debug)]
pub struct LocalRequest {
    pub bytes: Vec<u8>,
    pub reply: SyncSender<Vec<u8>>,
}

#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
#[derive(Debug)]
pub struct LocalControl {
    datagrams: DatagramQueue,
    commands: Receiver<LocalRequest>,
    stopped: Arc<AtomicBool>,
    datagram_reader: Option<JoinHandle<()>>,
    udp_port: u16,
    command_port: u16,
}

#[cfg(any(target_arch = "wasm32", target_os = "hermit"))]
#[derive(Debug)]
pub struct LocalControl {
    _private: (),
}

#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
impl LocalControl {
    pub fn bind(udp_port: u16, command_port: u16) -> io::Result<Self> {
        Self::bind_waking(udp_port, command_port, || {})
    }

    /// Wake a desktop event loop when a command or a new batch of datagrams is queued.
    pub fn bind_waking(
        udp_port: u16,
        command_port: u16,
        wake: impl Fn() + Send + Sync + 'static,
    ) -> io::Result<Self> {
        Self::bind_waking_with_reply_timeout(udp_port, command_port, TIMEOUT, wake)
    }

    /// Keep the usual socket I/O limits while allowing longer editor operations to finish.
    pub fn bind_waking_with_reply_timeout(
        udp_port: u16,
        command_port: u16,
        reply_timeout: Duration,
        wake: impl Fn() + Send + Sync + 'static,
    ) -> io::Result<Self> {
        let udp = UdpSocket::bind((Ipv4Addr::LOCALHOST, udp_port))?;
        let udp_port = udp.local_addr()?.port();
        udp.set_read_timeout(Some(Duration::from_millis(25)))?;
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, command_port))?;
        let command_port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;
        let (sender, commands) = mpsc::sync_channel(16);
        let stopped = Arc::new(AtomicBool::new(false));
        let datagrams = Arc::new(Mutex::new(VecDeque::with_capacity(DATAGRAM_CAPACITY)));
        let wake = Arc::new(wake);
        let udp_stop = Arc::clone(&stopped);
        let udp_queue = Arc::clone(&datagrams);
        let udp_wake = Arc::clone(&wake);
        let datagram_reader = thread::Builder::new()
            .name("local-control-udp".into())
            .spawn(move || {
                receive_datagrams(udp, udp_queue, &udp_stop, &*udp_wake);
            })?;
        let stop = stopped.clone();
        let command_reader = thread::Builder::new()
            .name("local-control-tcp".into())
            .spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = serve(stream, &sender, &*wake, reply_timeout);
                        }
                        Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(4));
                        }
                        Err(_) => break,
                    }
                }
            });
        if let Err(error) = command_reader {
            stopped.store(true, Ordering::Release);
            let _ = datagram_reader.join();
            return Err(error);
        }
        Ok(Self {
            datagrams,
            commands,
            stopped,
            datagram_reader: Some(datagram_reader),
            udp_port,
            command_port,
        })
    }

    pub fn datagram(&self, buffer: &mut [u8]) -> Option<usize> {
        let packet = self.datagrams.lock().ok()?.pop_front()?;
        let len = buffer.len().min(packet.len());
        buffer[..len].copy_from_slice(&packet[..len]);
        Some(len)
    }

    /// Take the currently queued batch. The first later packet wakes the event loop again.
    pub fn take_datagrams(&self) -> VecDeque<Vec<u8>> {
        let mut queue = self
            .datagrams
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::mem::take(&mut *queue)
    }

    pub fn command(&self) -> Option<LocalRequest> {
        self.commands.try_recv().ok()
    }

    pub fn ports(&self) -> io::Result<(u16, u16)> {
        Ok((self.udp_port, self.command_port))
    }
}

#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
impl Drop for LocalControl {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        if let Some(reader) = self.datagram_reader.take() {
            let _ = reader.join();
        }
    }
}

#[cfg(any(target_arch = "wasm32", target_os = "hermit"))]
impl LocalControl {
    pub fn bind(_udp_port: u16, _command_port: u16) -> io::Result<Self> {
        Err(unsupported_local_control_error())
    }

    pub fn bind_waking(
        _udp_port: u16,
        _command_port: u16,
        _wake: impl Fn() + Send + Sync + 'static,
    ) -> io::Result<Self> {
        Err(unsupported_local_control_error())
    }

    pub fn bind_waking_with_reply_timeout(
        _udp_port: u16,
        _command_port: u16,
        _reply_timeout: Duration,
        _wake: impl Fn() + Send + Sync + 'static,
    ) -> io::Result<Self> {
        Err(unsupported_local_control_error())
    }

    pub fn datagram(&self, _buffer: &mut [u8]) -> Option<usize> {
        None
    }

    pub fn take_datagrams(&self) -> VecDeque<Vec<u8>> {
        VecDeque::new()
    }

    pub fn command(&self) -> Option<LocalRequest> {
        None
    }

    pub fn ports(&self) -> io::Result<(u16, u16)> {
        Err(unsupported_local_control_error())
    }
}

#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
fn receive_datagrams(
    udp: UdpSocket,
    datagrams: DatagramQueue,
    stop: &AtomicBool,
    wake: &impl Fn(),
) {
    let mut buffer = [0; MAX_LOCAL_DATAGRAM_BYTES + 1];
    while !stop.load(Ordering::Acquire) {
        match udp.recv(&mut buffer) {
            Ok(len) if len <= MAX_LOCAL_DATAGRAM_BYTES => {
                let mut queue = datagrams
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let needs_wake = queue.is_empty();
                if queue.len() == DATAGRAM_CAPACITY {
                    queue.pop_front();
                }
                queue.push_back(buffer[..len].to_vec());
                drop(queue);
                if needs_wake {
                    wake();
                }
            }
            Ok(_) => {}
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) => {}
            Err(_) => break,
        }
    }
}

#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
fn read_line(stream: &TcpStream) -> io::Result<Vec<u8>> {
    let mut line = Vec::new();
    BufReader::new(stream)
        .take(MAX_LINE + 1)
        .read_until(b'\n', &mut line)?;
    if line.len() as u64 > MAX_LINE || line.pop() != Some(b'\n') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Incomplete local control line",
        ));
    }
    Ok(line)
}

#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
fn send_line(stream: &mut TcpStream, line: &[u8]) -> io::Result<()> {
    if line.len() as u64 >= MAX_LINE || line.contains(&b'\n') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid local control line",
        ));
    }
    stream.write_all(line)?;
    stream.write_all(b"\n")
}

#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
fn configure(stream: &TcpStream) -> io::Result<()> {
    // BSD sockets can inherit the listener's nonblocking mode on accept.
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(TIMEOUT))?;
    stream.set_write_timeout(Some(TIMEOUT))
}

#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
fn serve(
    mut stream: TcpStream,
    sender: &SyncSender<LocalRequest>,
    wake: &impl Fn(),
    reply_timeout: Duration,
) -> io::Result<()> {
    configure(&stream)?;
    let bytes = read_line(&stream)?;
    let (reply, response) = mpsc::sync_channel(1);
    sender
        .try_send(LocalRequest { bytes, reply })
        .map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "Local editor is busy"))?;
    wake();
    let line = response
        .recv_timeout(reply_timeout)
        .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "Local editor did not respond"))?;
    send_line(&mut stream, &line)
}

pub fn request_local_control(port: u16, line: &[u8]) -> io::Result<Vec<u8>> {
    request_local_control_with_reply_timeout(port, line, TIMEOUT)
}

#[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
pub fn request_local_control_with_reply_timeout(
    port: u16,
    line: &[u8],
    reply_timeout: Duration,
) -> io::Result<Vec<u8>> {
    let address = (Ipv4Addr::LOCALHOST, port).into();
    let mut stream = TcpStream::connect_timeout(&address, TIMEOUT)?;
    configure(&stream)?;
    send_line(&mut stream, line)?;
    stream.set_read_timeout(Some(reply_timeout))?;
    read_line(&stream)
}

#[cfg(any(target_arch = "wasm32", target_os = "hermit"))]
pub fn request_local_control_with_reply_timeout(
    _port: u16,
    _line: &[u8],
    _reply_timeout: Duration,
) -> io::Result<Vec<u8>> {
    Err(unsupported_local_control_error())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_error_reports_unsupported_kind() {
        let err = unsupported_local_control_error();
        assert_eq!(err.kind(), io::ErrorKind::Unsupported);
    }

    #[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
    #[test]
    fn datagrams_wake_and_survive_a_waiting_tcp_command() {
        let (woke, wake_signal) = mpsc::sync_channel(8);
        let control = LocalControl::bind_waking(0, 0, move || {
            let _ = woke.try_send(());
        })
        .unwrap();
        let (udp_port, command_port) = control.ports().unwrap();
        let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, command_port)).unwrap();
        configure(&client).unwrap();
        send_line(&mut client, b"command in flight").unwrap();
        wake_signal.recv_timeout(TIMEOUT).unwrap();
        let request = control.command().unwrap();

        let sender = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        sender
            .send_to(b"first", (Ipv4Addr::LOCALHOST, udp_port))
            .unwrap();
        wake_signal.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(
            control.take_datagrams().into_iter().collect::<Vec<_>>(),
            [b"first".to_vec()]
        );

        sender
            .send_to(
                &[0; MAX_LOCAL_DATAGRAM_BYTES + 1],
                (Ipv4Addr::LOCALHOST, udp_port),
            )
            .unwrap();
        sender
            .send_to(b"second", (Ipv4Addr::LOCALHOST, udp_port))
            .unwrap();
        wake_signal.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(
            control.take_datagrams().into_iter().collect::<Vec<_>>(),
            [b"second".to_vec()]
        );
        request.reply.send(b"done".to_vec()).unwrap();
        assert_eq!(read_line(&client).unwrap(), b"done");

        drop(control);
        assert!(UdpSocket::bind((Ipv4Addr::LOCALHOST, udp_port)).is_ok());
    }

    #[cfg(not(any(target_arch = "wasm32", target_os = "hermit")))]
    #[test]
    fn local_control_waits_for_the_request_after_accept() {
        let (woke, wake_signal) = mpsc::sync_channel(1);
        let control = LocalControl::bind_waking(0, 0, move || {
            let _ = woke.try_send(());
        })
        .unwrap();
        let (_, port) = control.ports().unwrap();
        let mut client = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        configure(&client).unwrap();
        thread::sleep(Duration::from_millis(40));
        send_line(&mut client, b"request").unwrap();
        wake_signal.recv_timeout(TIMEOUT).unwrap();
        let limit = std::time::Instant::now() + TIMEOUT;
        let request = loop {
            if let Some(request) = control.command() {
                break request;
            }
            assert!(
                std::time::Instant::now() < limit,
                "request never reached the editor"
            );
            thread::sleep(Duration::from_millis(4));
        };
        assert_eq!(request.bytes, b"request");
        request.reply.send(b"response".to_vec()).unwrap();
        assert_eq!(read_line(&client).unwrap(), b"response");
    }
}
