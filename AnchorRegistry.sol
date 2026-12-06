// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;
/// Illustrative deployment adapter. NOT compiled, audited or deployed here.
contract AnchorRegistry {
    address public immutable publisher;
    uint64 public nextEpoch;
    mapping(uint64 => bytes32) public roots;
    event Anchored(uint64 indexed epoch, bytes32 root);
    constructor(address p) { require(p != address(0)); publisher = p; }
    function anchor(uint64 epoch, bytes32 root) external {
        require(msg.sender == publisher, "publisher");
        require(epoch == nextEpoch, "sequence");
        roots[epoch] = root;
        nextEpoch = epoch + 1;
        emit Anchored(epoch, root);
    }
}
